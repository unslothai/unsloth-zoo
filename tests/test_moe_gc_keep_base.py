# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
import torch.nn as nn

import unsloth_zoo.gradient_checkpointing as GC
from unsloth_zoo.temporary_patches import moe_gc_keep_base as KB
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG
from unsloth_zoo.temporary_patches import moe_lora_fold as LF
from unsloth_zoo.temporary_patches import moe_utils as MU

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not MU._check_torch_grouped_mm_supported(),
    reason = "needs CUDA with torch._grouped_mm",
)
_ENV = ("UNSLOTH_MOE_GC_KEEP_BASE", "UNSLOTH_MOE_GC_KEEP_BASE_MB", "UNSLOTH_MOE_LORA_FOLD", "UNSLOTH_MOE_GC_SAME_ROUTING",
        "UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_MOE_RECOMPUTE", "UNSLOTH_MOE_NF4_FUSED", "UNSLOTH_MOE_SELECTIVE_DEQUANT")


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")   # unset is fused auto on sm120 (no fold / kept base there)
    # The kept base needs grouped_mm; auto picks unsloth_triton on ROCm gfx1151.
    monkeypatch.setenv("UNSLOTH_MOE_BACKEND", "grouped_mm")
    MU.select_moe_backend.cache_clear()
    MU._TRITON_GROUPED_MM_POLICY.clear()
    KB.KEEP_BASE_STATS.clear()
    KB._ORDER.clear()
    GC.MOE_GC_ROUTING_STATS.clear()
    yield
    MU.select_moe_backend.cache_clear()
    MU._TRITON_GROUPED_MM_POLICY.clear()
    assert getattr(GC._GC_ROUTING_TLS, "frame", None) is None


def _nf4(w):
    from bitsandbytes.nn import Params4bit
    E, N, K = w.shape
    p = Params4bit(w.reshape(-1, K).cpu(), requires_grad = False, quant_type = "nf4", blocksize = 64,
                   compress_statistics = True, quant_storage = torch.uint8).to("cuda")
    p._original_shape = torch.Size((E, N, K))
    p.quant_state.dtype = torch.bfloat16
    return p


class Experts(nn.Module):
    def __init__(self, E, H, I, nf4 = False, seed = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w1 = (torch.randn(E, 2 * I, H, generator = g) * H ** -0.5).to(torch.bfloat16)
        w2 = (torch.randn(E, H, I, generator = g) * I ** -0.5).to(torch.bfloat16)
        self.num_experts = E
        if nf4:
            self.gate_up_proj, self.down_proj = _nf4(w1), _nf4(w2)
        else:
            self.gate_up_proj = nn.Parameter(w1.cuda(), requires_grad = False)
            self.down_proj = nn.Parameter(w2.cuda(), requires_grad = False)
        self.act_fn = nn.SiLU()


class Layer(nn.Module):

    def __init__(self, E = 8, H = 128, I = 96, k = 2, r = 16, nf4 = False, seed = 0, gu_lora = True, dn_lora = True):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 10)
        self.router = nn.Linear(H, E, bias = False).to("cuda", torch.bfloat16)
        with torch.no_grad():
            self.router.weight.copy_(torch.randn(E, H, generator = g) * H ** -0.5)
        self.experts = Experts(E, H, I, nf4, seed)
        self.k = k
        mk = lambda *s: nn.Parameter((torch.randn(*s, generator = g) * 0.05).cuda())
        self.gu = nn.ParameterList([mk(E, H, r), mk(E, r, 2 * I)]) if gu_lora else None
        self.dn = nn.ParameterList([mk(E, I, r), mk(E, r, H)]) if dn_lora else None

    def forward(self, x):
        w, idx = torch.topk(torch.softmax(self.router(x).float(), -1), self.k, -1)
        w = (w / w.sum(-1, keepdim = True)).to(x.dtype)
        for name, lora in (("gate_up_proj", self.gu), ("down_proj", self.dn)):
            setattr(self.experts, MU.moe_lora_stash_name(name), None if lora is None else (lora[0], lora[1], 2.0))
        return x + MU.forward_moe_backend(self.experts, x, idx, w)


def _step(layers, x0, checkpointer = GC.Unsloth_Gradient_Checkpointer):
    for p in layers.parameters():
        p.grad = None
    x = x0.detach().clone().requires_grad_(True)
    h = x
    for layer in layers:
        h = checkpointer.apply(layer, h)
    loss = (h.float() ** 2).mean()
    loss.backward()
    grads = [p.grad.clone() for p in layers.parameters() if p.grad is not None]
    return loss.detach(), x.grad.clone(), grads


def _x(T = 64, H = 128):
    return (torch.randn(T, H, generator = torch.Generator().manual_seed(5)) * 0.5).cuda().to(torch.bfloat16)


@needs_gpu
@pytest.mark.parametrize("checkpointer", [GC.Unsloth_Gradient_Checkpointer, GC.Unsloth_Offloaded_Gradient_Checkpointer])
@pytest.mark.parametrize("nf4", [False, True])
def test_separated_lora_bitwise(monkeypatch, checkpointer, nf4):
    if nf4:
        pytest.importorskip("bitsandbytes")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "0")
    layers = nn.ModuleList([Layer(seed = 0, nf4 = nf4), Layer(seed = 1, nf4 = nf4)]).train()
    x0 = _x()
    calls = []
    real = MU._base_grouped_mm
    monkeypatch.setattr(MU, "_base_grouped_mm", lambda *a, **k: calls.append(torch.is_grad_enabled()) or real(*a, **k))
    first = MU._grouped_addmm_plan   # the base product that starts from the LoRA
    monkeypatch.setattr(MU, "_grouped_addmm_plan", lambda *a, **k: calls.append(torch.is_grad_enabled()) or first(*a, **k))
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0, checkpointer)
    calls_off = list(calls)
    calls.clear()
    assert KB.KEEP_BASE_STATS["stored"] == 0
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    on = _step(layers, x0, checkpointer)
    assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1])
    assert len(on[2]) == len(off[2]) == 2 * (1 + 4)
    for a, b in zip(on[2], off[2]):
        assert torch.equal(a, b)
    # 2 layers x 2 projections: first pass + replay without the switch, first pass only with it.
    assert len(calls_off) == 8, calls_off
    assert calls == [False] * 4, calls
    assert KB.KEEP_BASE_STATS["stored"] == 4 and KB.KEEP_BASE_STATS["reused"] == 4
    assert KB.kept_base_bytes() == 0


@needs_gpu
def test_nf4_dequant_passes(monkeypatch):
    pytest.importorskip("bitsandbytes")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    layers = nn.ModuleList([Layer(nf4 = True)]).train()
    x0 = _x()
    n = []
    real = MU._dequantize_bnb4bit_full
    monkeypatch.setattr(MU, "_dequantize_bnb4bit_full", lambda p: n.append(1) or real(p))
    for keep, want in (("0", 6), ("1", 4)):
        monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", keep)
        n.clear()
        _step(layers, x0)
        assert len(n) == want, (keep, len(n))


@needs_gpu
def test_budget_evicts_oldest_and_stays_exact(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "0")
    layers = nn.ModuleList([Layer(seed = s) for s in range(3)]).train()
    x0 = _x()
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0)
    # One layer's bf16 gate_up + down is 80 KiB, so the cap fits about one layer.
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", str(100 / 1024))
    on = _step(layers, x0)
    assert KB.KEEP_BASE_STATS["evicted"] > 0 and KB.KEEP_BASE_STATS["missing"] > 0
    assert KB.KEEP_BASE_STATS["bytes_peak"] <= 100 * 1024
    for a, b in zip([on[0], on[1], *on[2]], [off[0], off[1], *off[2]]):
        assert torch.equal(a, b)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "0")
    KB.KEEP_BASE_STATS.clear()
    _step(layers, x0)
    assert KB.KEEP_BASE_STATS["stored"] == 0


def _suspended_step(layers, x0, checkpointer = GC.Unsloth_Gradient_Checkpointer):
    for p in layers.parameters():
        p.grad = None
    x = x0.detach().clone().requires_grad_(True)
    h = x
    with KB.keep_base_suspended():
        for layer in layers:
            h = checkpointer.apply(layer, h)
    loss = (h.float() ** 2).mean()
    loss.backward()
    return loss.detach(), x.grad.clone(), [p.grad.clone() for p in layers.parameters() if p.grad is not None]


@needs_gpu
@pytest.mark.parametrize("fold", ["0", "1"])
def test_suspended_keeps_no_16bit_base_and_matches_off(monkeypatch, fold):
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", fold)
    layers = nn.ModuleList([Layer(seed = 0), Layer(seed = 1)]).train()
    x0 = _x()
    calls = []
    real = MU._base_grouped_mm
    monkeypatch.setattr(MU, "_base_grouped_mm", lambda *a, **k: calls.append(torch.is_grad_enabled()) or real(*a, **k))
    first = MU._grouped_addmm_plan
    monkeypatch.setattr(MU, "_grouped_addmm_plan", lambda *a, **k: calls.append(torch.is_grad_enabled()) or first(*a, **k))
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0)
    calls_off = list(calls)
    calls.clear()
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    sus = _suspended_step(layers, x0)
    for a, b in zip([sus[0], sus[1], *sus[2]], [off[0], off[1], *off[2]]):
        assert torch.equal(a, b)
    assert len(sus[2]) == len(off[2])
    assert calls == calls_off, (calls, calls_off)
    assert KB.KEEP_BASE_STATS["stored"] == 0 and KB.KEEP_BASE_STATS["reused"] == 0
    assert KB.KEEP_BASE_STATS["missing"] == 0 and KB.KEEP_BASE_STATS["mismatch"] == 0
    assert KB.KEEP_BASE_STATS["suspended"] == 4
    assert KB.kept_base_bytes() == 0
    _step(layers, x0)
    assert KB.KEEP_BASE_STATS["stored"] == 4 and KB.KEEP_BASE_STATS["reused"] == 4


@needs_gpu
def test_suspended_still_keeps_a_quantized_base(monkeypatch):
    pytest.importorskip("bitsandbytes")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    layers = nn.ModuleList([Layer(nf4 = True)]).train()
    n = []
    real = MU._dequantize_bnb4bit_full
    monkeypatch.setattr(MU, "_dequantize_bnb4bit_full", lambda p: n.append(1) or real(p))
    _suspended_step(layers, _x())
    assert len(n) == 4 and KB.KEEP_BASE_STATS["suspended"] == 0
    assert KB.KEEP_BASE_STATS["stored"] == 2 and KB.KEEP_BASE_STATS["reused"] == 2


def test_suspended_marks_only_first_pass_frames(monkeypatch):
    frame_in, frame_out = GC.CheckpointRoutingFrame(), GC.CheckpointRoutingFrame()
    module = nn.Linear(2, 2).train()
    with KB.keep_base_suspended():
        with KB.keep_base_suspended():
            assert KB.keep_base_slot(module, (frame_in, 0, False)) is not None
        assert KB._SUSPENDED.depth == 1
        KB.keep_base_slot(module, (frame_out, 0, True))
    assert KB._SUSPENDED.depth == 0
    KB.keep_base_slot(module, (frame_out, 0, False))
    assert frame_in in KB._DECLINED and frame_out not in KB._DECLINED
    assert KB._unquantized(torch.zeros(1, dtype = torch.bfloat16))
    assert not KB._unquantized(torch.zeros(1, dtype = torch.int8))


@needs_gpu
def test_no_routing_frame_no_keep(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    layers = nn.ModuleList([Layer()]).train()
    _step(layers, _x())
    assert KB.KEEP_BASE_STATS["stored"] == 0 and KB.KEEP_BASE_STATS["reused"] == 0


@needs_gpu
@pytest.mark.parametrize("gu_lora,dn_lora", [(True, False), (False, True), (False, False)])
def test_partial_lora_bitwise(monkeypatch, gu_lora, dn_lora):
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "0")
    layers = nn.ModuleList([Layer(gu_lora = gu_lora, dn_lora = dn_lora)]).train()
    x0 = _x()
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    on = _step(layers, x0)
    for a, b in zip([on[0], on[1], *on[2]], [off[0], off[1], *off[2]]):
        assert torch.equal(a, b)
    assert KB.KEEP_BASE_STATS["reused"] == 2


@needs_gpu
@pytest.mark.parametrize("nf4", [False, True])
def test_with_lora_fold(monkeypatch, nf4):
    """Gradients compare on one layer: with two, rounding can flip a near-tied top-k in layer 1."""
    if nf4:
        pytest.importorskip("bitsandbytes")
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    MU._TRITON_GROUPED_MM_POLICY.clear()
    if torch.cuda.get_device_capability() < (8, 0) or not MG.triton_grouped_available(torch.device("cuda")):
        pytest.skip("Triton grouped GEMM unavailable")
    x0 = _x()

    def run(mods, fold, keep):
        monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", fold)
        monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", keep)
        MU._TRITON_GROUPED_MM_POLICY.clear()
        loss, dx, grads = _step(mods, x0)
        return [loss, dx, *grads]

    two = nn.ModuleList([Layer(seed = 0, nf4 = nf4), Layer(seed = 1, nf4 = nf4)]).train()
    LF.LORA_FOLD_STATS["kept"] = 0
    run(two, "1", "1")
    assert LF.LORA_FOLD_STATS["kept"] == 4   # 2 layers x 2 projections, in the replay
    assert KB.KEEP_BASE_STATS["reused"] == 4
    one = nn.ModuleList([Layer(seed = 0, nf4 = nf4)]).train()
    sep = run(one, "0", "0")
    on = run(one, "1", "1")
    for a, b in zip(on, run(one, "1", "0")):
        assert torch.equal(a, b)   # what is kept has the LoRA in it, so nothing is rounded twice
    for a, b in zip(on, sep):
        cos = torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim = 0)
        assert cos > 0.9999, cos
        assert ((a.double() - b.double()).norm() / b.double().norm()) < 2e-2


def _small_lora_share(out, x, offsets, weight, a, b):
    """Share of the LoRA term of size 2e-4 that is in out, against a float32 product."""
    dot = square = 0.0
    lo = 0
    for e, hi in enumerate(offsets.tolist()):
        rows = x[lo:hi].detach().float()
        term = rows @ a[e].float() @ b[e].float()
        dot += ((out[lo:hi].detach().float() - rows @ weight[e].float()) * term).sum().item()
        square += term.square().sum().item()
        lo = hi
    return dot / square


@needs_gpu
@pytest.mark.parametrize("how", ["kept", "kept_16bit", "chunks", "routed"])
def test_a_small_lora_is_not_rounded_away(monkeypatch, how):
    pytest.importorskip("bitsandbytes")
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    MU._TRITON_GROUPED_MM_POLICY.clear()
    if torch.cuda.get_device_capability() < (8, 0) or not MG.triton_grouped_available(torch.device("cuda")):
        pytest.skip("Triton grouped GEMM unavailable")
    E, N, K, r, M = 8, 512, 256, 16, 512
    g = torch.Generator("cuda").manual_seed(1)
    stack = (torch.randn(E, N, K, generator = g, device = "cuda") * K ** -0.5).to(torch.bfloat16)
    param = stack.requires_grad_(False) if how == "kept_16bit" else _nf4(stack)
    if how == "chunks":
        monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "3")
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1" if how == "routed" else "auto")
    expert = torch.randint(0, 5 if how == "routed" else E, (M,), generator = g, device = "cuda").sort().values
    counts = torch.bincount(expert, minlength = E)
    offsets = counts.cumsum(0, dtype = torch.int32)
    provider = lambda experts = None: MU._get_base_weight(param, torch.bfloat16, counts, experts).transpose(-2, -1)
    weight = provider().float()
    x0 = torch.randn(M, K, generator = g, device = "cuda").to(torch.bfloat16)
    a0 = torch.randn(E, K, r, generator = g, device = "cuda") * K ** -0.5
    b0 = torch.randn(E, r, N, generator = g, device = "cuda") * r ** -0.5 * 2e-4
    plan = MU._selective_dequant_plan((param,), counts, M) if how in ("chunks", "routed") else None
    assert (plan is not None) == (how in ("chunks", "routed"))
    if plan is not None:
        assert len(plan.chunks) == (3 if how == "chunks" else 1)

    def run(plan, slots):
        x, a, b = (t.clone().requires_grad_(True) for t in (x0, a0, b0))
        for slot in slots:
            with torch.set_grad_enabled(slot is None or slot.replaying):
                out, left = MU._moe_base_and_lora(
                    x, offsets, provider, True, plan, (a, b, 1.0), param, slot, "down",
                )
            assert left is None
            share = _small_lora_share(out, x0, offsets, weight, a0, b0)
            assert 0.9 < share < 1.1, share
        out.backward(torch.ones_like(out))
        return out.detach(), x.grad, a.grad, b.grad

    plain = run(None, [None])
    if plan is None:
        frame, module = GC.CheckpointRoutingFrame(), nn.Identity()
        got = run(None, [KB.KeepSlot(frame, 0, replaying, module) for replaying in (False, True)])
        assert KB.KEEP_BASE_STATS["reused"] == 1
        assert all(torch.equal(a, b) for a, b in zip(got, plain))
    else:
        for a, b in zip(run(plan, [None]), plain):
            assert (a.float() - b.float()).norm() <= 5e-3 * b.float().norm()


@needs_gpu
def test_nf4_auto_above_cap_takes_kept_path(monkeypatch):
    pytest.importorskip("bitsandbytes")
    from unsloth_zoo.temporary_patches import moe_nf4_grouped as NF
    if not NF._device_ok(torch.device("cuda"), "auto"):
        pytest.skip("the fused NF4 GEMM needs CUDA sm80+ (not ROCm)")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")
    layers = nn.ModuleList([Layer(nf4 = True)]).train()
    x0 = _x()
    monkeypatch.setenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", "1")     # 64 tokens x 2 / 8 experts = 16 rows: above
    before = NF.NF4_FUSED_STATS["launches"]
    _step(layers, x0)
    assert NF.NF4_FUSED_STATS["launches"] == before and KB.KEEP_BASE_STATS["reused"] == 2
    monkeypatch.setenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", "64")
    KB.KEEP_BASE_STATS.clear()
    _step(layers, x0)
    assert NF.NF4_FUSED_STATS["launches"] > before and KB.KEEP_BASE_STATS["stored"] == 0


@needs_gpu
def test_packed_nf4_products_are_kept_too(monkeypatch):
    pytest.importorskip("bitsandbytes")
    from unsloth_zoo.temporary_patches import moe_nf4_grouped as NF
    if not NF._device_ok(torch.device("cuda"), "1"):
        pytest.skip("the fused NF4 GEMM needs CUDA sm80+ (not ROCm)")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "1")
    layers = nn.ModuleList([Layer(nf4 = True)]).train()
    x0, runs = _x(), []
    for keep, launches in (("0", 6), ("1", 4)):   # first pass, replay, input gradient; two products each
        monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", keep)
        before = NF.NF4_FUSED_STATS["launches"]
        runs.append(_step(layers, x0))
        assert NF.NF4_FUSED_STATS["launches"] == before + launches
    assert KB.KEEP_BASE_STATS["reused"] == 2 and KB.kept_base_bytes() == 0
    off, on = runs
    assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1])
    assert len(on[2]) == len(off[2]) == 5 and all(torch.equal(a, b) for a, b in zip(on[2], off[2]))


class _Headroom(nn.Module):

    def __init__(self, layer, gib, state, outputs):
        super().__init__()
        self.layer, self.gib, self.state, self.outputs = layer, gib, state, outputs

    def forward(self, x):
        self.state["gib"] = self.gib
        out = self.layer(x)
        self.outputs.setdefault(id(self), []).append(out.detach().clone())
        return out


@needs_gpu
@pytest.mark.parametrize("fold", ["0", "1"])
def test_auto_dequant_chunk_decision_is_per_checkpoint_call(monkeypatch, fold):
    pytest.importorskip("bitsandbytes")
    for name in ("UNSLOTH_MOE_SELECTIVE_DEQUANT", "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "UNSLOTH_MOE_DEQUANT_MAX_MB"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", fold)
    if fold == "1":
        monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
        MU._TRITON_GROUPED_MM_POLICY.clear()
        if torch.cuda.get_device_capability() < (8, 0) or not MG.triton_grouped_available(torch.device("cuda")):
            pytest.skip("Triton grouped GEMM unavailable")
    # 8 experts x 48 KiB gate_up = 384 KiB, against a cap of 2.5% x 4 MiB = 102 KiB.
    index = torch.cuda.current_device()
    monkeypatch.setitem(MU._DEVICE_TOTAL_BYTES, index, 4 * 2**20)
    state = {"gib": 0.0}
    monkeypatch.setattr(MU, "_device_headroom_bytes", lambda i: (int(state["gib"] * 2**30), lambda: int(state["gib"] * 2**30)))
    plans = []
    real_plan = MU._selective_dequant_plan
    monkeypatch.setattr(MU, "_selective_dequant_plan", lambda *a, **k: (lambda p: plans.append((state["gib"], p is None)) or p)(real_plan(*a, **k)))
    outputs = {}
    layers = []
    for seed, gib in ((0, 8.0), (1, 0.0)):
        layer = Layer(seed = seed, nf4 = True)
        layer.experts._unsloth_dequant_scratch_fraction = 0.025
        layers.append(_Headroom(layer, gib, state, outputs))
    layers = nn.ModuleList(layers).train()
    _step(layers, _x())
    # First pass A (whole), B (chunked); replay B then A, each as its first pass.
    assert plans == [(8.0, True), (0.0, False), (0.0, False), (8.0, True)], plans
    for wrapper in layers:
        first, replay = outputs[id(wrapper)]
        assert torch.equal(first, replay)
    assert KB.KEEP_BASE_STATS["reused"] == 2
