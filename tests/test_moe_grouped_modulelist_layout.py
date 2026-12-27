# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import os

import pytest
import torch
import torch.nn as nn

from unsloth_zoo.temporary_patches import moe_grouped_modulelist as ML
from unsloth_zoo.temporary_patches import moe_ready_epoch

import test_moe_grouped_modulelist_lora as L  # noqa: E402  (pytest puts tests/ on sys.path)
from test_mxfp4_stacked_experts import _assert_rounded_once  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (L.DEV == "cuda" and ML._grouped_mm_supported()),
    reason = "needs CUDA torch._grouped_mm",
)


@pytest.fixture(autouse = True)
def _fresh_view_probe(monkeypatch):
    """A latched False view-safe flag would keep the copy and make bitwise checks vacuous."""
    from unsloth_zoo.temporary_patches import moe_utils
    monkeypatch.setattr(moe_utils, "_TRANSPOSED_VIEW_GROUPED_MM_SAFE", None)
    if not moe_utils._transposed_view_grouped_mm_is_safe():
        pytest.skip("view probe failed on this device: the copy is kept by design")


@contextlib.contextmanager
def _dtype(dt):
    old = L.DT
    L.DT = dt
    try:
        yield
    finally:
        L.DT = old


@contextlib.contextmanager
def _copy_layout(monkeypatch):
    fix, gu, dn = ML._grouped_mm_fix, ML._build_gate_up_stack, ML._build_down_stack
    with monkeypatch.context() as m:
        m.setattr(ML, "_build_gate_up_stack", lambda *a: gu(*a).contiguous())
        m.setattr(ML, "_build_down_stack", lambda *a: dn(*a).contiguous())
        m.setattr(ML, "_grouped_mm_fix", lambda x, w, offs: fix(x, w.contiguous(), offs))
        yield


def _block(base, dt, lora, policy, routing, seed = 0):
    with _dtype(dt):
        model, blk = L.build("qwen3", base = base, r = 8, seed = seed)
    if not lora:
        for ex in blk.experts:
            for n in ("gate_proj", "up_proj", "down_proj"):
                setattr(ex, n, getattr(ex, n).base_layer)
    else:
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
    blk.gate.weight.requires_grad_(True)
    if routing == "skewed":
        with torch.no_grad():
            blk.gate.weight[5:] = -1.0     # positive inputs: experts 5+ are never routed
            blk.gate.weight[0] += 0.05
    n = ML.enable_grouped_moe(model, verbose = False, recompute = policy == "recompute", cache = policy == "cache")
    assert n == 1, ML.LAST_DECLINE
    blk.train()
    return model, blk


def _step(blk, x, gout, ckpt):
    blk.zero_grad(set_to_none = True)
    x = x.detach().clone().requires_grad_(True)
    if ckpt:
        from torch.utils.checkpoint import checkpoint
        out = checkpoint(lambda t: blk.forward(t)[0], x, use_reentrant = False)
    else:
        out = blk.forward(x)[0]
    (out.float() * gout).sum().backward()
    grads = {n: p.grad.clone() for n, p in blk.named_parameters() if p.grad is not None}
    return out.detach(), x.grad.clone(), grads


def _assert_bitwise(new, ref):
    (o, dx, g), (ro, rdx, rg) = new, ref
    assert torch.equal(o, ro), "output"
    assert torch.equal(dx, rdx), "dX"
    assert set(g) == set(rg) and "gate.weight" in g
    for k in rg:
        assert torch.equal(g[k], rg[k]), k


def _one_kernel_for_view_and_copy(monkeypatch):
    """torch's bf16 product may pick another kernel for a view (RTX 3090). Then both must round the same sum once, and
    the step goes on with the copy's product, so all that is not torch's kernel stays bit exact."""
    real = torch._grouped_mm

    def product(x, w, offs = None, **kwargs):
        out = real(x, w, offs = offs, **kwargs)
        if w.is_contiguous():
            return out
        dy = torch.randn(out.shape, generator = torch.Generator().manual_seed(7)).to(out)
        pairs = []
        with torch.enable_grad():
            for weight in (w, w.contiguous()):
                rows = x.detach().clone().requires_grad_(True)
                y = real(rows, weight.detach(), offs = offs, **kwargs)
                pairs.append((y.detach(), torch.autograd.grad(y, rows, dy)[0]))
        if all(torch.equal(a, b) for a, b in zip(*pairs)):
            return out
        for y, dx in pairs:
            _assert_rounded_once(y, x, w, offs)
            _assert_rounded_once(dx, dy, w.transpose(1, 2), offs)
        return real(x, w.contiguous(), offs = offs, **kwargs)

    monkeypatch.setattr(torch, "_grouped_mm", product)


def _inputs(dt, routing, seed = 1):
    torch.manual_seed(seed)
    x = torch.randn(1, L.T, L.H, device = "cuda", dtype = dt)
    if routing == "skewed":
        x = x.abs()
    gout = torch.randn(1, L.T, L.H, device = "cuda", dtype = torch.float32)
    return x, gout


def _backend(monkeypatch, backend):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1" if backend == "triton" else "0")
    if backend == "triton":
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
        if not mg.triton_grouped_available(torch.device("cuda", torch.cuda.current_device())) \
                or torch.cuda.get_device_capability() < (8, 0):
            pytest.skip("Triton generic grouped GEMM unavailable")
        return mg.GENERIC_CALLS
    return None


@pytest.mark.parametrize("routing", ["uniform", "skewed"])
@pytest.mark.parametrize("policy", ["recompute", "pinned", "cache"])
@pytest.mark.parametrize("base", ["nf4", "bf16"])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("backend", ["torch", "triton"])
@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "frozen"])
def test_view_layout_bitwise_equals_copy_layout(lora, backend, dt, base, policy, routing, monkeypatch):
    calls = _backend(monkeypatch, backend)
    model, blk = _block(base, dt, lora, policy, routing)
    x, gout = _inputs(dt, routing)
    if routing == "skewed":
        with torch.no_grad():
            sel = torch.topk(blk.gate(x.view(-1, L.H)), L.TOPK, dim = -1).indices
        counts = torch.bincount(sel.flatten(), minlength = L.E)
        assert (counts == 0).sum() >= 3 and counts.max() >= L.T * 0.9
    before = (ML.CALLS["grouped"], dict(calls) if calls is not None else None)
    views = []
    real_ok = ML._view_weight_ok
    monkeypatch.setattr(ML, "_view_weight_ok", lambda w: views.append(real_ok(w)) or views[-1])
    if backend == "torch" and dt == torch.bfloat16:
        _one_kernel_for_view_and_copy(monkeypatch)
    new = _step(blk, x, gout, ckpt = False)
    monkeypatch.setattr(ML, "_view_weight_ok", real_ok)
    if backend == "torch":
        assert any(views) == (policy != "cache"), views
    assert ML.CALLS["grouped"] == before[0] + 1
    if calls is not None:
        assert calls["gemm"] > before[1]["gemm"], "Triton generic GEMM not engaged"
    blk.__dict__.pop("_cached_gate_up", None)
    blk.__dict__.pop("_cached_down", None)
    with _copy_layout(monkeypatch):
        ref = _step(blk, x, gout, ckpt = False)
    _assert_bitwise(new, ref)


@pytest.mark.parametrize("policy", ["recompute", "pinned"])
@pytest.mark.parametrize("backend", ["torch", "triton"])
@pytest.mark.parametrize("base", ["nf4", "bf16"])
def test_view_layout_bitwise_under_nonreentrant_checkpoint(base, backend, policy, monkeypatch):
    _backend(monkeypatch, backend)
    model, blk = _block(base, torch.bfloat16, True, policy, "uniform")
    x, gout = _inputs(torch.bfloat16, "uniform")
    new = _step(blk, x, gout, ckpt = True)
    with _copy_layout(monkeypatch):
        ref = _step(blk, x, gout, ckpt = True)
    _assert_bitwise(new, ref)
    _assert_bitwise(new, _step(blk, x, gout, ckpt = False))


@pytest.mark.parametrize("base", ["nf4", "bf16"])
def test_builders_return_transposed_views(base):
    model, blk = _block(base, torch.bfloat16, False, "recompute", "uniform")
    spec = blk._unsloth_moe_spec
    builders = [ML._build_gate_up_stack, ML._build_down_stack, ML._bnb_build_gate_up_stack, ML._bnb_build_down_stack]
    if base == "nf4":
        # The pointer-table NF4 kernel is CUDA-only: elsewhere _nf4_* return None by design.
        from unsloth_zoo.temporary_patches.gpt_oss_grouped_qlora import stacked_dequant_available
        if stacked_dequant_available(torch.device("cuda", torch.cuda.current_device())):
            builders += [ML._nf4_build_gate_up_stack, ML._nf4_build_down_stack]
    for build in builders:
        w = build(blk.experts, spec, torch.bfloat16)
        assert w is not None, build.__name__
        assert not w.is_contiguous() and w.transpose(1, 2).is_contiguous(), build.__name__
    gu = ML._build_gate_up_stack(blk.experts, spec, torch.bfloat16)
    assert gu.shape == (L.E, L.H, 2 * L.I)
    for e in (0, L.E - 1):
        g = ML._expert_weight(blk.experts[e].gate_proj, torch.bfloat16)
        u = ML._expert_weight(blk.experts[e].up_proj, torch.bfloat16)
        assert torch.equal(gu[e].t(), torch.cat((g, u), 0))


def test_gemms_take_views_and_backward_reads_the_stack(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    model, blk = _block("nf4", torch.bfloat16, False, "recompute", "uniform")
    x, gout = _inputs(torch.bfloat16, "uniform")
    seen, real = [], torch._grouped_mm

    def spy(a, w, offs = None, **kw):
        if w.dim() == 3 and w.shape[0] == L.E:
            seen.append((tuple(w.shape), w.is_contiguous()))
        return real(a, w, offs = offs, **kw)

    monkeypatch.setattr(torch, "_grouped_mm", spy)
    _step(blk, x, gout, ckpt = False)
    assert seen == [((L.E, L.H, 2 * L.I), False), ((L.E, L.I, L.H), False),
                    ((L.E, L.H, L.I), True), ((L.E, 2 * L.I, L.H), True)], seen
    seen.clear()
    monkeypatch.setattr(moe_utils, "_TRANSPOSED_VIEW_GROUPED_MM_SAFE", False)
    _step(blk, x, gout, ckpt = False)
    assert all(c for _, c in seen) and len(seen) == 4, seen


def test_unaligned_view_keeps_the_copy():
    w = torch.randn(3, 20, 12, device = "cuda", dtype = torch.bfloat16)   # [E, N, K]: K * 2 = 24 bytes
    v = w.transpose(1, 2)
    assert not ML._view_weight_ok(v)
    x = torch.randn(9, 12, device = "cuda", dtype = torch.bfloat16)
    offs = torch.tensor([2, 2, 9], device = "cuda", dtype = torch.int32)
    assert torch.equal(ML._grouped_mm_fix(x, v, offs), ML._grouped_mm_fix(x, v.contiguous(), offs))


@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "frozen"])
@pytest.mark.parametrize("policy", ["recompute", "pinned"])
def test_compile_fullgraph_no_graph_breaks(lora, policy, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    model, blk = _block("bf16", torch.bfloat16, lora, policy, "uniform")
    x, gout = _inputs(torch.bfloat16, "uniform")
    torch._dynamo.reset()
    explain = torch._dynamo.explain(blk.forward)(x)
    assert explain.graph_break_count == 0, explain.break_reasons
    torch._dynamo.reset()
    # CALLS counts only eager calls, so under compile check the per-expert loop never runs.
    loop_calls = []
    orig = blk.__dict__["_orig_moe_forward"]
    blk._orig_moe_forward = lambda *a, **k: loop_calls.append(1) or orig(*a, **k)
    try:
        compiled = torch.compile(blk.forward, fullgraph = True)
        xx = x.detach().clone().requires_grad_(True)
        out = compiled(xx)[0]
        (out.float() * gout).sum().backward()
    finally:
        blk._orig_moe_forward = orig
    assert not loop_calls, "compiled call fell back to the per-expert loop"
    ref = _step(blk, x, gout, ckpt = False)
    assert (out.detach().float() - ref[0].float()).abs().max().item() < 5e-2


def _engages(blk, x):
    before = ML.CALLS["grouped"]
    with torch.no_grad():
        blk.forward(x)
    return ML.CALLS["grouped"] - before == 1


@pytest.mark.parametrize("fast", ["1", "0"])
def test_signature_tracks_lora_rank_change_via_data(fast, monkeypatch):
    """Assigning .data keeps the Parameter; needs per-expert ones, as stacked weights are fresh views."""
    monkeypatch.setenv("UNSLOTH_MOE_STACKED_LORA", "0")
    monkeypatch.setenv("UNSLOTH_MOE_FAST_READY", fast)
    model, blk = L.build("qwen3")
    L.enable(model, blk)
    x = torch.randn(1, 64, L.H, device = "cuda", dtype = L.DT)
    assert _engages(blk, x)
    p = blk.experts[3].up_proj
    A, B = p.lora_A["default"].weight, p.lora_B["default"].weight
    A.data = torch.zeros(4, A.shape[1], device = A.device, dtype = A.dtype)
    B.data = torch.zeros(B.shape[0], 4, device = B.device, dtype = B.dtype)
    # A hook-less edit is seen per call with UNSLOTH_MOE_FAST_READY=0, else at the next bump.
    if fast == "1":
        moe_ready_epoch.bump()
    assert not _engages(blk, x)
    assert ML.LAST_DECLINE["reason"] == "up_proj LoRA: scaling / rank differ across experts"


def test_signature_tracks_base_weight_shape():
    model, blk = L.build("qwen3")
    spec = ML._BLOCK_SPECS["Qwen3MoeSparseMoeBlock"]
    key = ML._ready_signature(blk.experts, spec)[0]
    w = blk.experts[2].down_proj.base_layer.weight
    w.data = w.data[:, : L.I // 2].clone()
    assert ML._ready_signature(blk.experts, spec)[0] != key


@pytest.mark.parametrize("fast", ["1", "0"])
def test_signature_tracks_lora_variant_entry(fast, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_FAST_READY", fast)
    bump = moe_ready_epoch.bump if fast == "1" else (lambda: None)
    model, blk = L.build("qwen3")
    for ex in blk.experts:
        for n in ("gate_proj", "up_proj", "down_proj"):
            getattr(ex, n).lora_variant = {"default": None}
    L.enable(model, blk)
    x = torch.randn(1, 64, L.H, device = "cuda", dtype = L.DT)
    assert _engages(blk, x)
    state = lambda: ML._cached_state(blk, blk.experts, blk._unsloth_moe_spec, x.device, x.dtype)
    blk.experts[6].gate_proj.lora_variant["default"] = object()
    bump()
    assert state() == "gate_proj LoRA: DoRA / LoRA variant"
    blk.experts[6].gate_proj.lora_variant["default"] = None
    bump()
    assert isinstance(state(), dict) and _engages(blk, x)
