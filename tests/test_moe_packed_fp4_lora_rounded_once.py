# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A LoRA on packed experts is added before the base product is rounded to 16 bit."""

import copy
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

peft = pytest.importorskip("peft")

from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
from unsloth_zoo.mxfp4_stacked_experts import Mxfp4StackedExperts
from unsloth_zoo.packed_experts import (
    _PackedExpertParam,
    quantize_experts_fp8_block,
    quantize_experts_mxfp4,
    quantize_experts_mxfp8,
    quantize_experts_nvfp4,
)
from unsloth_zoo.temporary_patches import moe_experts_interface as MEI
from unsloth_zoo.temporary_patches import moe_utils as MU
from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4

BF16 = torch.bfloat16
E, H, I, M, R = 4, 128, 96, 2048, 8


@pytest.fixture(autouse = True)
def _patch_moe_peft(monkeypatch):
    MEI.patch_experts_interface()
    MU.patch_param_wrapper_for_moe()
    patch_peft_param_wrapper_mxfp4()
    monkeypatch.setattr(MU, "_check_torch_grouped_mm_supported", lambda *a, **k: True)
    monkeypatch.setattr(MU, "_SELECTED_MOE_BACKEND", "grouped_mm")


class _SimpleGatedExperts(nn.Module):
    def __init__(self, with_bias = False, seed = 0):
        super().__init__()
        self.num_experts = E
        self.hidden_dim = H
        self.intermediate_dim = I
        self.act_fn = F.silu
        g = torch.Generator().manual_seed(seed)
        self.gate_up_proj = nn.Parameter(
            (torch.randn(E, 2 * I, H, generator = g) * 0.08).to(BF16)
        )
        self.down_proj = nn.Parameter(
            (torch.randn(E, H, I, generator = g) * 0.08).to(BF16)
        )
        if with_bias:
            self.gate_up_proj_bias = nn.Parameter(
                (torch.randn(E, 2 * I, generator = g) * 0.02).to(BF16), requires_grad = False
            )
            self.down_proj_bias = nn.Parameter(
                (torch.randn(E, H, generator = g) * 0.02).to(BF16), requires_grad = False
            )

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return MU.forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)


class _SimpleUngatedExperts(nn.Module):
    def __init__(self, seed = 0):
        super().__init__()
        self.num_experts = E
        self.hidden_dim = H
        self.intermediate_dim = I
        self.act_fn = lambda x: F.relu(x).square()
        g = torch.Generator().manual_seed(seed)
        self.up_proj = nn.Parameter((torch.randn(E, I, H, generator = g) * 0.08).to(BF16))
        self.down_proj = nn.Parameter((torch.randn(E, H, I, generator = g) * 0.08).to(BF16))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return MU.forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)


class _ToyQ8GgufExpertParam(_PackedExpertParam):
    """GGUF Q8_0: 34 bytes per 32 cols."""

    packed_format = "gguf"

    def __new__(cls, data, requires_grad = False, **kwargs):
        scales = kwargs.pop("packed_scales", None)
        if scales is None:
            scales = torch.empty((0,), dtype = torch.float32, device = data.device)
        param = super().__new__(
            cls, data, requires_grad = requires_grad, packed_scales = scales, **kwargs
        )
        param.ggml_type = 8
        return param

    def packed_dims(self):
        return self.data.shape[0], self.data.shape[1], (self.data.shape[2] // 34) * 32

    def packed_grouped_mm(self, x, counts, transpose_b):
        from unsloth_zoo.gguf_kernels.ops import gguf_grouped_mm

        return gguf_grouped_mm(
            x,
            self.as_subclass(torch.Tensor),
            self.ggml_type,
            self.packed_dims(),
            counts,
            transpose_b,
        )

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        from unsloth_zoo.gguf_kernels.ops import dequantize_gguf

        E_dim, N_dim, row_bytes = codes.shape
        dense = dequantize_gguf(
            codes.as_subclass(torch.Tensor),
            self.ggml_type,
            (E_dim, N_dim, (row_bytes // 34) * 32),
            dtype = dtype,
        )
        return dense.transpose(-2, -1).contiguous() if transpose else dense


def _quantize_q8_0(weight_enk: torch.Tensor) -> _ToyQ8GgufExpertParam:
    E_dim, N_dim, K_dim = weight_enk.shape
    assert K_dim % 32 == 0
    blocks = weight_enk.float().view(E_dim, N_dim, K_dim // 32, 32)
    amax = blocks.abs().amax(dim = -1)
    d = (amax / 127.0).to(torch.float16)
    inv = torch.where(d.float() > 0, 1.0 / d.float(), torch.zeros_like(amax))
    qs = torch.clamp(torch.round(blocks * inv.unsqueeze(-1)), -128, 127).to(torch.int8)
    raw = torch.cat([d.unsqueeze(-1).view(torch.uint8), qs.view(torch.uint8)], dim = -1).reshape(
        E_dim, N_dim, (K_dim // 32) * 34
    )
    return _ToyQ8GgufExpertParam(raw.contiguous(), packed_dtype = BF16)


def _pack_experts(module: nn.Module, fmt: str):
    packed_mod = copy.deepcopy(module)
    dense_ref = copy.deepcopy(module)
    names = ("up_proj", "down_proj") if hasattr(module, "up_proj") else ("gate_up_proj", "down_proj")
    for name in names:
        w = getattr(packed_mod, name).detach()
        if fmt == "nvfp4":
            p = quantize_experts_nvfp4(w, BF16, transposed = False)
            deq = p.dequantize(BF16)
        elif fmt == "mxfp4":
            p = quantize_experts_mxfp4(w, BF16, transposed = False)
            deq = mxfp4_dequantize_torch(p.data, p.mxfp4_scales, dtype = BF16, transpose = False)
        elif fmt == "mxfp8":
            p = quantize_experts_mxfp8(w, BF16, transposed = False)
            deq = p.dequantize(BF16)
        elif fmt == "fp8_block":
            p = quantize_experts_fp8_block(w, BF16, transposed = False)
            deq = p.dequantize(BF16)
        elif fmt == "gguf":
            p = _quantize_q8_0(w)
            deq = p.dequantize(BF16)
        else:
            raise ValueError(fmt)
        packed_mod._parameters[name] = p
        with torch.no_grad():
            getattr(dense_ref, name).copy_(deq)
            getattr(dense_ref, name).requires_grad_(False)
    return packed_mod, dense_ref


def _wrap_single_proj_lora(experts_mod: nn.Module, proj_name: str, dense_w: torch.Tensor, size: float):
    holder = nn.Module()
    holder.experts = experts_mod
    torch.manual_seed(0)
    cfg = peft.LoraConfig(
        r = R,
        lora_alpha = R,
        target_modules = [],
        target_parameters = [f"experts.{proj_name}"],
    )
    pm = peft.get_peft_model(holder, cfg, autocast_adapter_dtype = False)
    wrapper = pm.base_model.model.experts
    A = wrapper.lora_A["default"].weight
    B = wrapper.lora_B["default"].weight
    with torch.no_grad():
        g = torch.Generator().manual_seed(7)
        A.copy_((torch.randn(A.shape, generator = g) * (A.shape[-1] ** -0.5)).to(BF16))
        B.copy_(torch.randn(B.shape, generator = g, dtype = BF16))
        # Below half a BF16 ULP of the base outputs.
        delta = wrapper.get_delta_weight("default").float()
        B.mul_(size * dense_w.float().norm() / delta.norm())
    return pm.to(BF16).train()


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "gguf", "fp8_block"])
@pytest.mark.parametrize("size", [2e-4, 1e-4])
@pytest.mark.parametrize("proj_name", ["down_proj", "gate_up_proj"])
def test_packed_moe_experts_small_lora_rounds_once_without_saving_16bit_weights(
    fmt, size, proj_name
):
    with_bias = fmt == "nvfp4" and size == 2e-4
    base_mod = _SimpleGatedExperts(with_bias = with_bias, seed = 3)
    packed_mod, dense_ref = _pack_experts(base_mod, fmt)
    dense_w = getattr(dense_ref, proj_name).detach()

    pm_packed = _wrap_single_proj_lora(packed_mod, proj_name, dense_w, size)
    pm_dense = _wrap_single_proj_lora(copy.deepcopy(dense_ref), proj_name, dense_w, size)

    g = torch.Generator().manual_seed(13)
    x = torch.randn(M, H, generator = g, dtype = BF16, requires_grad = True)
    dy = torch.randn(M, H, generator = g, dtype = BF16)
    top_k_index = torch.arange(M * 2). remainder(E).view(M, 2)
    top_k_weights = torch.full((M, 2), 0.5, dtype = BF16)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        y = pm_packed.base_model.model.experts(x, top_k_index, top_k_weights)

    # No dequantized expert stack is saved.
    full_3d_shapes = {(E, 2 * I, H), (E, H, 2 * I), (E, H, I), (E, I, H)}
    assert not any(
        t.is_floating_point()
        and t.element_size() >= 2
        and t.dim() == 3
        and tuple(t.shape) in full_3d_shapes
        for t in saved
    )
    assert not any(
        t.dtype == torch.float32 and t.dim() == 2 and t.shape[0] >= M for t in saved
    )

    params = [p for p in pm_packed.parameters() if p.requires_grad]
    grads = torch.autograd.grad(y, [x, *params], dy)

    # FP32 oracle, rounded once, same weights and LoRA.
    pm_fp32 = copy.deepcopy(pm_dense).float()
    fp32_experts = pm_fp32.base_model.model.experts
    x_f32 = x.detach().float().requires_grad_(True)
    y_fp32_on = fp32_experts(x_f32, top_k_index, top_k_weights.float())
    fp32_params = [p for p in pm_fp32.parameters() if p.requires_grad]
    fp32_grads = torch.autograd.grad(y_fp32_on, [x_f32, *fp32_params], dy.float())

    with torch.no_grad():
        fp32_experts.lora_B["default"].weight.zero_()
        y_fp32_off = fp32_experts(x.detach().float(), top_k_index, top_k_weights.float())
    term = y_fp32_on.detach() - y_fp32_off

    wrapper = pm_packed.base_model.model.experts
    with torch.no_grad():
        saved_B = wrapper.lora_B["default"].weight.clone()
        wrapper.lora_B["default"].weight.zero_()
        y_off = pm_packed.base_model.model.experts(x.detach(), top_k_index, top_k_weights)
        wrapper.lora_B["default"].weight.copy_(saved_B)

    kept = ((y.detach().float() - y_off.float()) * term).sum() / term.square().sum()
    assert 0.8 < kept < 1.2, f"{fmt} {proj_name} size={size}: kept={kept.item():.4f}"

    for g_got, g_f32 in zip(grads, fp32_grads):
        assert F.cosine_similarity(g_got.float().flatten(), g_f32.flatten(), dim = 0) > 0.999
        rel_l2 = (g_got.float() - g_f32).norm() / g_f32.norm().clamp_min(1e-12)
        assert rel_l2 < 1.5e-2, f"{fmt} {proj_name} size={size}: grad rel_l2={rel_l2.item():.5f}"


def test_ungated_packed_moe_and_non_reentrant_checkpoint_and_frozen_input_round_once():
    base_mod = _SimpleUngatedExperts(seed = 5)
    packed_mod, dense_ref = _pack_experts(base_mod, "nvfp4")
    pm = _wrap_single_proj_lora(packed_mod, "down_proj", dense_ref.down_proj.detach(), 2e-4)
    experts = pm.base_model.model.experts

    g = torch.Generator().manual_seed(19)
    x_frozen = torch.randn(M, H, generator = g, dtype = BF16, requires_grad = False)
    dy = torch.randn(M, H, generator = g, dtype = BF16)
    top_k_index = torch.arange(M * 2).remainder(E).view(M, 2)
    top_k_weights = torch.full((M, 2), 0.5, dtype = BF16)

    # Layer 0: a frozen input still rounds once and trains LoRA.
    y0 = experts(x_frozen, top_k_index, top_k_weights)
    lora_params = [p for p in pm.parameters() if p.requires_grad]
    gA, gB = torch.autograd.grad(y0, lora_params, dy)
    assert gA.abs().max() > 0 and gB.abs().max() > 0

    fp32_mod = copy.deepcopy(dense_ref).float()
    delta_w = experts.get_delta_weight("default").detach().float()
    if tuple(delta_w.shape) != tuple(fp32_mod.down_proj.shape):
        delta_w = delta_w.transpose(-2, -1)
    with torch.no_grad():
        off_f32 = fp32_mod(x_frozen.float(), top_k_index, top_k_weights.float())
        fp32_mod.down_proj.add_(delta_w)
        on_f32 = fp32_mod(x_frozen.float(), top_k_index, top_k_weights.float())
        saved_B = experts.lora_B["default"].weight.clone()
        experts.lora_B["default"].weight.zero_()
        y_off = experts(x_frozen, top_k_index, top_k_weights)
        experts.lora_B["default"].weight.copy_(saved_B)
    term = on_f32 - off_f32
    kept = ((y0.detach().float() - y_off.float()) * term).sum() / term.square().sum()
    assert 0.9 < kept < 1.1, f"frozen input kept={kept.item():.4f}"

    # Non-reentrant checkpoint must save the same tensor count on replay.
    x_req = x_frozen.clone().requires_grad_(True)
    y_ckpt = checkpoint(
        lambda inp: experts(inp, top_k_index, top_k_weights), x_req, use_reentrant = False
    )
    torch.testing.assert_close(y_ckpt, y0, rtol = 0, atol = 0)
    gx, gA2, gB2 = torch.autograd.grad(y_ckpt, [x_req, *lora_params], dy)
    assert gx is not None
    torch.testing.assert_close(gA2, gA, rtol = 1e-4, atol = 1e-5)
    torch.testing.assert_close(gB2, gB, rtol = 1e-4, atol = 1e-5)


def test_mxfp4_stacked_experts_small_lora_rounds_once_and_kill_switch_disables(monkeypatch):
    g = torch.Generator().manual_seed(29)
    stacked = Mxfp4StackedExperts(E, H, I, F.silu, fused_gate_up_act = False, dtype = BF16, device = "cpu")
    with torch.no_grad():
        for n, p in stacked.named_parameters():
            lo, hi = (121, 126) if n.endswith("_scales") else (0, 256)
            p.copy_(torch.randint(lo, hi, p.shape, dtype = torch.uint8, generator = g))
    stacked.finalize()
    dense_down = mxfp4_dequantize_torch(
        stacked.down_proj.data, stacked.down_proj.mxfp4_scales, dtype = BF16, transpose = True
    )
    pm = _wrap_single_proj_lora(stacked, "down_proj", dense_down, 2e-4)
    experts = pm.base_model.model.experts

    x = torch.randn(M, H, generator = g, dtype = BF16, requires_grad = True)
    top_k_index = torch.arange(M * 2).remainder(E).view(M, 2)
    top_k_weights = torch.full((M, 2), 0.5, dtype = BF16)

    y = experts(x, top_k_index, top_k_weights)
    with torch.no_grad():
        saved_B = experts.lora_B["default"].weight.clone()
        experts.lora_B["default"].weight.zero_()
        y_off = experts(x.detach(), top_k_index, top_k_weights)
        experts.lora_B["default"].weight.copy_(saved_B)
    assert not torch.equal(y.detach(), y_off)
    diff_elems = int((y.detach() != y_off).sum())
    assert diff_elems > 20

    # Kill switch: base is rounded first again.
    monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    with torch.no_grad():
        y_disabled = experts(x.detach(), top_k_index, top_k_weights)
    assert int((y_disabled != y_off).sum()) < diff_elems // 2


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "mxfp8", "gguf"])
@pytest.mark.parametrize("switch", ["env", "rollout rounding"])
def test_switches_restore_the_old_order(fmt, switch, monkeypatch):
    packed_mod, dense_ref = _pack_experts(_SimpleGatedExperts(seed = 3), fmt)
    pm = _wrap_single_proj_lora(packed_mod, "down_proj", dense_ref.down_proj.detach(), 2e-4)
    experts = pm.base_model.model.experts
    x = torch.randn(M, H, generator = torch.Generator().manual_seed(13), dtype = BF16)
    index = torch.arange(M * 2).remainder(E).view(M, 2)
    weights = torch.full((M, 2), 0.5, dtype = BF16)
    seen = []
    real = MU._mxfp4_base_grouped_mm

    def spy(*args, **kwargs):
        seen.append(args[6] is not None)
        return real(*args, **kwargs)

    monkeypatch.setattr(MU, "_mxfp4_base_grouped_mm", spy)
    with torch.no_grad():
        experts(x, index, weights)  # the first call also probes how the forward reads its LoRA
        seen.clear()
        experts(x, index, weights)
    assert seen == [False, True]  # only the projection with a LoRA hands one over
    seen.clear()
    if switch == "env":
        monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    else:
        # The trainer sets this while following its vLLM rollouts' rounding.
        monkeypatch.setitem(sys.modules, "unsloth.kernels.utils", types.SimpleNamespace(LORA_FUSED_PASSES = False))
    with torch.no_grad():
        experts(x, index, weights)
    assert seen == [False, False]


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "gguf", "fp8_block"])
def test_compiled_experts_round_once_too(fmt, monkeypatch):
    """The LoRA term must reach the kernels under compile too, without a graph break."""
    packed_mod, dense_ref = _pack_experts(_SimpleGatedExperts(seed = 3), fmt)
    pm = _wrap_single_proj_lora(packed_mod, "down_proj", dense_ref.down_proj.detach(), 2e-4)
    experts = pm.base_model.model.experts
    index = torch.arange(M * 2).remainder(E).view(M, 2)
    weights = torch.full((M, 2), 0.5, dtype = BF16)
    x = torch.randn(M, H, generator = torch.Generator().manual_seed(13), dtype = BF16)
    dy = torch.randn(M, H, generator = torch.Generator().manual_seed(17), dtype = BF16)
    results = {}
    for switch in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", switch)
        run = lambda t: experts(t, index, weights)
        for name, fn in (("eager", run), ("compiled", torch.compile(run, backend = "aot_eager"))):
            xi = x.clone().requires_grad_(True)
            y = fn(xi)
            pm.zero_grad()
            y.backward(dy)
            results[name, switch] = [y.detach(), xi.grad] + [p.grad.clone() for p in pm.parameters() if p.requires_grad]
    eager, compiled = results["eager", "1"], results["compiled", "1"]
    # Eager FP8 blocks fold the LoRA into the product in 32 bit; compiled, its rounded term is added.
    same = torch.equal if fmt != "fp8_block" else lambda a, b: (a.float() - b.float()).norm() < 0.01 * a.float().norm()
    assert all(same(eager[i], compiled[i]) for i in (0, 2, 3))
    # Older PyTorch sums the input gradient's two parts in another order, in 16 bit.
    assert (eager[1].float() - compiled[1].float()).norm() < 0.01 * eager[1].float().norm()
    assert not torch.equal(results["compiled", "1"][0], results["compiled", "0"][0])


def _exact(x, dense, counts, addend, trans_b):
    ends = torch.cumsum(counts, 0).tolist()
    out, start = torch.empty(addend.shape, dtype = torch.float64), 0
    for e, end in enumerate(ends):
        w = dense[e].double()
        out[start:end] = x[start:end].double().cpu() @ (w.t() if trans_b else w).cpu()
        start = end
    return out + addend.double().cpu()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 60, 900, 3000])
@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "mxfp8", "gguf", "fp8_block"])
def test_kernels_add_before_they_round(fmt, trans_b, rows, dtype, monkeypatch):
    """Every route within one rounding of float64."""
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("no bfloat16")
    from unsloth_zoo.rocm_build import is_rocm_torch
    from unsloth_zoo.rocm_expert_tiles import rocm_tiles_on
    if is_rocm_torch(torch) and fmt in ("nvfp4", "mxfp4", "mxfp8") and not rocm_tiles_on(0):
        pytest.skip("this Radeon unpacks these experts first")
    from unsloth_zoo.packed_experts import packed_expert_grouped_linear
    n_exp, N, K = 8, 160, 128
    g = torch.Generator().manual_seed(rows)
    w = (torch.randn(n_exp, N, K, generator = g) * 0.05).to(torch.bfloat16).cuda()
    if fmt == "mxfp4":
        from unsloth_zoo.mxfp4_gemm import mxfp4_expert_grouped_mm
        p = quantize_experts_mxfp4(w, dtype, transposed = False)
        codes, scales = p.data, p.mxfp4_scales
        dense = mxfp4_dequantize_torch(codes, scales, dtype = torch.float32, transpose = False)
        product = lambda x, counts, addend: mxfp4_expert_grouped_mm(x, codes, scales, counts, trans_b, addend)
    else:
        quantize = {
            "nvfp4": quantize_experts_nvfp4, "mxfp8": quantize_experts_mxfp8, "fp8_block": quantize_experts_fp8_block,
        }.get(fmt)
        p = _quantize_q8_0(w) if quantize is None else quantize(w, dtype, transposed = False)
        dense = p.dequantize(dtype)  # the kernels round each weight to 16 bit too
        product = lambda x, counts, addend: packed_expert_grouped_linear(x, p, counts, trans_b, addend)
    if fmt == "gguf":
        from unsloth_zoo.gguf_kernels.ops import _rocm_adds_after
        if _rocm_adds_after(torch.device("cuda", 0), 8, rows / n_exp, trans_b):
            pytest.skip("faster added afterwards on this Radeon card")
    if fmt == "mxfp4":
        from unsloth_zoo.mxfp4_gemm import _rocm_adds_after as mxfp4_adds_after
        if mxfp4_adds_after(torch.device("cuda", 0), rows / n_exp, trans_b):
            pytest.skip("faster added afterwards on this Radeon card")
    counts = torch.bincount(torch.randint(0, n_exp, (rows,), generator = g), minlength = n_exp)
    x = torch.randn(rows, K if trans_b else N, generator = g).to(dtype).cuda().requires_grad_(True)
    addend = (torch.randn(rows, N if trans_b else K, generator = g) * 1e-3).to(dtype).cuda().requires_grad_(True)
    float_weights = []
    if fmt == "gguf" and trans_b:
        from unsloth_zoo.gguf_kernels import ops
        few = ops._few_rows(x, 8, (n_exp, N, K))
        if few is not None:
            grouped_rows = few.grouped_rows
            monkeypatch.setattr(few, "grouped_rows", lambda *a: float_weights.append(grouped_rows(*a)) or float_weights[-1])
    y = product(x, counts.to("cuda", torch.int32), addend)
    if any(float_weights):  # unsloth's kernel for a few rows does not round the weights
        dense = p.dequantize(torch.float32)
    want = _exact(x.detach(), dense, counts, addend.detach(), trans_b)
    ulp = torch.finfo(dtype).eps
    error = (y.detach().double().cpu() - want).abs()
    assert (error <= 0.55 * ulp * want.abs() * 2 + 2e-5).float().mean() > 0.99
    # On average the addend survives whole.
    base = product(x.detach(), counts.to("cuda", torch.int32), None)
    if rows >= 900:
        term = addend.detach().double().cpu()
        kept = (y.detach().double().cpu() - _exact(x.detach(), dense, counts, torch.zeros_like(addend), trans_b)).mul(term).sum() / term.square().sum()
        assert 0.9 < kept < 1.1
    assert base.shape == y.shape
    dy = torch.randn(y.shape, generator = g).to(dtype).cuda()
    gx, ga = torch.autograd.grad(y, [x, addend], dy)
    assert torch.equal(ga, dy)
    want_gx = _exact(dy, dense, counts, torch.zeros_like(x), not trans_b)
    assert (gx.double().cpu() - want_gx).norm() < 4 * ulp * want_gx.norm()


@pytest.mark.parametrize("arch,rocm,joins", [
    ("gfx1201", True, True), ("gfx1201:sramecc-:xnack-", True, True), ("gfx1200", True, True), ("gfx1151", True, False),
    ("gfx1030", True, False), ("", True, False), ("", False, True),
])
def test_rx_9000_joins_the_lora_inside_the_kernel_other_radeon_cards_do_not(monkeypatch, arch, rocm, joins):
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *a: rocm)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(gcnArchName = arch))
    rows = types.SimpleNamespace(dtype = BF16, device = torch.device("cuda", 0))
    monkeypatch.setitem(sys.modules, "unsloth.kernels.utils", types.SimpleNamespace(LORA_FUSED_PASSES = True))
    assert MU._lora_joins_packed_base(rows) is joins
    gguf = types.SimpleNamespace(packed_format = "gguf")
    assert MU._lora_joins_packed_base(rows, gguf) is (joins or arch == "gfx1151")
    monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    assert MU._lora_joins_packed_base(rows) is MU._lora_joins_packed_base(rows, gguf) is False


def test_radeon_adds_the_lora_afterwards_where_the_kernel_was_slower(monkeypatch):
    from unsloth_zoo.gguf_kernels import ops
    from unsloth_zoo.gguf_kernels.formats import GGMLType as T

    gpu, cpu = torch.device("cuda", 0), torch.device("cpu")
    monkeypatch.setattr(ops, "is_rocm_torch", lambda *a: True)
    monkeypatch.setattr(ops, "_grouped_tile", lambda *a: None)
    monkeypatch.setattr(ops, "_rocm_card", lambda index: "gfx1201")
    assert not ops._rocm_adds_after(gpu, T.Q4_K, 500, True) and not ops._rocm_adds_after(gpu, T.Q4_K, 500, False)
    assert not ops._rocm_adds_after(gpu, T.MXFP4, 40, True) and ops._rocm_adds_after(gpu, T.MXFP4, 40, False)
    assert not ops._rocm_adds_after(gpu, T.Q6_K, 32, True) and ops._rocm_adds_after(gpu, T.Q6_K, 33, True)
    for on in (True, False):  # timed on Radeon RX 9000 only
        monkeypatch.setattr(ops, "rocm_tiles_on", lambda index, on = on: on)
        for ggml_type in (T.Q2_K, T.IQ1_M, T.TQ1_0, T.TQ2_0):
            assert ops._rocm_adds_after(gpu, ggml_type, 17, True) is not on
            assert ops._rocm_adds_after(gpu, ggml_type, 8, False) is not on
        assert ops._rocm_adds_after(gpu, T.TQ1_0, 8, True) is not on and ops._rocm_adds_after(gpu, T.Q3_K, 8, True) is not on
        assert ops._rocm_adds_after(gpu, T.Q3_K, 8, False)
        assert ops._rocm_adds_after(gpu, T.Q2_K, 8, True) and ops._rocm_adds_after(gpu, T.Q2_K, 16, True)
        assert ops._rocm_adds_after(gpu, T.Q2_K, 1, True) is not on
    assert not ops._rocm_adds_after(cpu, T.MXFP4, 40, False)
    monkeypatch.setattr(ops, "is_rocm_torch", lambda *a: False)
    assert not ops._rocm_adds_after(gpu, T.MXFP4, 40, False)
