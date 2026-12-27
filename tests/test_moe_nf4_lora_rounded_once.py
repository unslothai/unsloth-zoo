# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""4-bit (NF4) experts: the kernel adds the LoRA term to the fp32 product, before it is rounded to 16 bit."""

import copy
import importlib.machinery
import inspect
import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

peft = pytest.importorskip("peft")
pytest.importorskip("triton")

try:
    from bitsandbytes.nn import Params4bit as _RealParams4bit
except Exception:
    _RealParams4bit = None

from unsloth_zoo.temporary_patches import moe_experts_interface as MEI  # noqa: E402
from unsloth_zoo.temporary_patches import moe_nf4_grouped as NF  # noqa: E402
from unsloth_zoo.temporary_patches import moe_utils as MU  # noqa: E402
from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as MB  # noqa: E402
from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4  # noqa: E402

BF16 = torch.bfloat16
E, H, I, M, R = 4, 128, 96, 1024, 16

_HAS_TARGET_PARAMETERS = "target_parameters" in inspect.signature(peft.LoraConfig.__init__).parameters
requires_target_parameters = pytest.mark.skipif(
    not _HAS_TARGET_PARAMETERS, reason = "peft lacks target_parameters on LoraConfig"
)

_NF4_CODE = torch.tensor(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ],
    dtype = torch.float32,
)


class Params4bit(nn.Parameter):
    """CPU-compatible Params4bit stand-in when bitsandbytes lacks a local CUDA driver or package."""

    def __new__(cls, data, quant_state = None, original_shape = None):
        obj = super().__new__(cls, data, requires_grad = False)
        obj.quant_state = quant_state
        obj._original_shape = original_shape
        obj.bnb_quantized = True
        return obj


def _params4bit_cls():
    return _RealParams4bit if _RealParams4bit is not None else Params4bit


def _make_nf4_param(weight_3d: torch.Tensor, nested: bool = True):
    shape = torch.Size(weight_3d.shape)
    numel = weight_3d.numel()
    bs = 64
    assert numel % bs == 0
    blocks = weight_3d.detach().float().cpu().reshape(-1, bs)
    raw_absmax = blocks.abs().amax(dim = -1).clamp_min(1e-8)
    normed = blocks / raw_absmax.unsqueeze(-1)
    idx = (normed.unsqueeze(-1) - _NF4_CODE).abs().argmin(dim = -1).to(torch.uint8).reshape(-1)
    packed = ((idx[0::2] << 4) | idx[1::2]).contiguous().reshape(-1, 1)

    if nested:
        bs2 = min(256, raw_absmax.numel())
        assert raw_absmax.numel() % bs2 == 0
        offset = raw_absmax.mean().reshape(1)
        centered = (raw_absmax - offset).reshape(-1, bs2)
        code2 = torch.linspace(-1.0, 1.0, 256, dtype = torch.float32)
        absmax2 = centered.abs().amax(dim = -1).clamp_min(1e-8)
        absmax_q = (
            ((centered / absmax2.unsqueeze(-1)).unsqueeze(-1) - code2)
            .abs()
            .argmin(dim = -1)
            .to(torch.uint8)
            .reshape(-1)
        )
        state2 = SimpleNamespace(absmax = absmax2, code = code2, blocksize = bs2, dtype = torch.float32)
        qs = SimpleNamespace(
            absmax = absmax_q,
            shape = shape,
            code = _NF4_CODE.clone(),
            blocksize = bs,
            quant_type = "nf4",
            dtype = BF16,
            nested = True,
            state2 = state2,
            offset = offset,
        )
    else:
        qs = SimpleNamespace(
            absmax = raw_absmax,
            shape = shape,
            code = _NF4_CODE.clone(),
            blocksize = bs,
            quant_type = "nf4",
            dtype = BF16,
            nested = False,
            state2 = None,
            offset = None,
        )

    if _RealParams4bit is not None:
        p = _RealParams4bit(
            packed, requires_grad = False, quant_state = qs, bnb_quantized = True, quant_type = "nf4"
        )
        p.quant_state = qs
        p._original_shape = shape
        return p
    return Params4bit(packed, quant_state = qs, original_shape = shape)


def _dequant_nf4_param(p) -> torch.Tensor:
    qs = p.quant_state
    nested = bool(getattr(qs, "nested", False))
    code2 = qs.state2.code if nested else qs.absmax
    absmax2 = qs.state2.absmax if nested else qs.absmax
    offset = qs.offset.reshape(-1) if nested else qs.absmax
    bs2 = qs.state2.blocksize if nested else 1
    flat = NF._decode_torch(
        p.data.reshape(-1), qs.absmax, code2, absmax2, offset, qs.code,
        int(torch.tensor(p._original_shape).prod().item()), qs.blocksize, bs2, nested, qs.dtype,
    )
    return flat.reshape(p._original_shape).to(BF16)


@pytest.fixture(autouse = True)
def _enable_nf4_fused_on_cpu(monkeypatch):
    pcls = _params4bit_cls()
    if _RealParams4bit is None:
        bnb_mod = types.ModuleType("bitsandbytes")
        bnb_mod.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes", loader = None)
        bnb_nn = types.ModuleType("bitsandbytes.nn")
        bnb_nn.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes.nn", loader = None)
        bnb_nn.Params4bit = pcls
        bnb_mod.nn = bnb_nn
        monkeypatch.setitem(sys.modules, "bitsandbytes", bnb_mod)
        monkeypatch.setitem(sys.modules, "bitsandbytes.nn", bnb_nn)
        monkeypatch.setattr(MU, "Params4bit", pcls)
        monkeypatch.setattr(MU, "HAS_BNB", True, raising = False)
        monkeypatch.setattr(MB, "Params4bit", pcls, raising = False)
        monkeypatch.setattr(MB, "HAS_BNB", True, raising = False)
    MEI.patch_experts_interface()
    MU.patch_param_wrapper_for_moe()
    MB.patch_peft_param_wrapper_4bit_expert_shape()
    patch_peft_param_wrapper_mxfp4()
    monkeypatch.setattr(MU, "_check_torch_grouped_mm_supported", lambda *a, **k: True)
    monkeypatch.setattr(MU, "_SELECTED_MOE_BACKEND", "grouped_mm")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "force")
    monkeypatch.delenv("UNSLOTH_LORA_FIRST_PEFT", raising = False)
    monkeypatch.setattr(NF, "_device_ok", lambda device, mode: mode != "0")
    monkeypatch.setattr(NF, "FAILED_SHAPES", {})
    orig_run_kernel = NF._run_kernel

    def _cpu_or_gpu_run_kernel(
        a, out, grid, packed, absmax, code2, absmax2, offset, code, ends, m_rows, m_hint, n_exp,
        inner, outer, s_i, s_j, pair, blocksize, blocksize2, nested, w_dtype, *extra, **kw
    ):
        if a.is_cuda:
            return orig_run_kernel(
                a, out, grid, packed, absmax, code2, absmax2, offset, code, ends, m_rows, m_hint, n_exp,
                inner, outer, s_i, s_j, pair, blocksize, blocksize2, nested, w_dtype, *extra, **kw
            )
        res = NF._launch_eager(
            a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
            blocksize, blocksize2, nested, w_dtype, *extra, **kw
        )
        out.copy_(res)

    monkeypatch.setattr(NF, "_run_kernel", _cpu_or_gpu_run_kernel)


class _Nf4GatedExperts(nn.Module):
    def __init__(self, nested = True, seed = 3):
        super().__init__()
        self.num_experts = E
        self.hidden_dim = H
        self.intermediate_dim = I
        self.act_fn = F.silu
        g = torch.Generator().manual_seed(seed)
        w1 = (torch.randn(E, 2 * I, H, generator = g) * 0.08).to(BF16)
        w2 = (torch.randn(E, H, I, generator = g) * 0.08).to(BF16)
        self.gate_up_proj = _make_nf4_param(w1, nested = nested)
        self.down_proj = _make_nf4_param(w2, nested = nested)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return MU.forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)


class _DenseGatedExperts(nn.Module):
    def __init__(self, nf4_mod: _Nf4GatedExperts):
        super().__init__()
        self.num_experts = E
        self.hidden_dim = H
        self.intermediate_dim = I
        self.act_fn = F.silu
        self.gate_up_proj = nn.Parameter(_dequant_nf4_param(nf4_mod.gate_up_proj), requires_grad = False)
        self.down_proj = nn.Parameter(_dequant_nf4_param(nf4_mod.down_proj), requires_grad = False)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return MU.forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)


def _wrap_peft_experts(experts_mod: nn.Module, proj_names, dense_ref: nn.Module, size: float):
    holder = nn.Module()
    holder.experts = experts_mod
    torch.manual_seed(0)
    cfg = peft.LoraConfig(
        r = R,
        lora_alpha = R,
        target_modules = [],
        target_parameters = [f"experts.{p}" for p in proj_names],
    )
    pm = peft.get_peft_model(holder, cfg, autocast_adapter_dtype = False)
    cur = pm.base_model.model.experts
    seed = 7
    while hasattr(cur, "lora_A"):
        pname = cur.parameter_name
        A = cur.lora_A["default"].weight
        B = cur.lora_B["default"].weight
        dense_w = getattr(dense_ref, pname).detach()
        with torch.no_grad():
            g = torch.Generator().manual_seed(seed)
            seed += 1
            A.copy_((torch.randn(A.shape, generator = g) * (A.shape[-1] ** -0.5)).to(BF16))
            B.copy_(torch.randn(B.shape, generator = g, dtype = BF16))
            delta = cur.get_delta_weight("default").float()
            B.mul_(size * dense_w.float().norm() / delta.norm())
        cur = cur.base_layer
    return pm.train()


def _zero_all_lora_b(wrapper):
    saved = []
    cur = wrapper
    while hasattr(cur, "lora_B"):
        B = cur.lora_B["default"].weight
        saved.append((B, B.detach().clone()))
        B.zero_()
        cur = cur.base_layer
    return saved


def _restore_all_lora_b(saved):
    for B, val in saved:
        B.copy_(val)


@requires_target_parameters
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("size", [2e-4, 1e-4])
@pytest.mark.parametrize("proj_names", [("down_proj",), ("gate_up_proj",), ("gate_up_proj", "down_proj")])
def test_a_small_lora_reaches_the_output_and_no_16bit_stack_is_saved(
    nested, size, proj_names
):
    nf4_mod = _Nf4GatedExperts(nested = nested, seed = 3)
    dense_ref = _DenseGatedExperts(nf4_mod)

    pm_nf4 = _wrap_peft_experts(nf4_mod, proj_names, dense_ref, size)
    pm_fp32 = _wrap_peft_experts(copy.deepcopy(dense_ref), proj_names, dense_ref, size).float()

    g = torch.Generator().manual_seed(13)
    x = torch.randn(M, H, generator = g, dtype = BF16, requires_grad = True)
    dy = torch.randn(M, H, generator = g, dtype = BF16)
    top_k_index = torch.arange(M * 2).remainder(E).view(M, 2)
    top_k_weights = torch.full((M, 2), 0.5, dtype = BF16)

    # Warm up the one-time ParamWrapper stash-read probe before counting steady-state kernel calls.
    with torch.no_grad():
        _ = pm_nf4.base_model.model.experts(x[:8].detach(), top_k_index[:8], top_k_weights[:8])

    NF.NF4_FUSED_STATS["calls"] = 0
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        y = pm_nf4.base_model.model.experts(x, top_k_index, top_k_weights)
    assert NF.NF4_FUSED_STATS["calls"] == 2

    # Never saves a dequantized 16-bit 3D expert stack or an FP32 [M, N] output buffer.
    full_3d_shapes = {(E, 2 * I, H), (E, H, 2 * I), (E, H, I), (E, I, H)}
    assert not any(
        t.is_floating_point() and t.element_size() >= 2 and t.dim() == 3 and tuple(t.shape) in full_3d_shapes
        for t in saved
    )
    assert not any(t.dtype == torch.float32 and t.dim() == 2 and t.shape[0] >= M for t in saved)

    params = [p for p in pm_nf4.parameters() if p.requires_grad]
    grads = torch.autograd.grad(y, [x, *params], dy)

    fp32_experts = pm_fp32.base_model.model.experts
    x_f32 = x.detach().float().requires_grad_(True)
    y_fp32_on = fp32_experts(x_f32, top_k_index, top_k_weights.float())
    fp32_params = [p for p in pm_fp32.parameters() if p.requires_grad]
    fp32_grads = torch.autograd.grad(y_fp32_on, [x_f32, *fp32_params], dy.float())

    with torch.no_grad():
        st_f32 = _zero_all_lora_b(fp32_experts)
        y_fp32_off = fp32_experts(x.detach().float(), top_k_index, top_k_weights.float())
        _restore_all_lora_b(st_f32)

        st_nf4 = _zero_all_lora_b(pm_nf4.base_model.model.experts)
        y_off = pm_nf4.base_model.model.experts(x.detach(), top_k_index, top_k_weights)
        _restore_all_lora_b(st_nf4)

    term = y_fp32_on.detach() - y_fp32_off
    kept = ((y.detach().float() - y_off.float()) * term).sum() / term.square().sum()
    assert 0.85 < kept < 1.15, f"nested={nested} projs={proj_names} size={size}: kept={kept.item():.4f}"

    for g_got, g_f32 in zip(grads, fp32_grads):
        assert F.cosine_similarity(g_got.float().flatten(), g_f32.flatten(), dim = 0) > 0.999
        rel_l2 = (g_got.float() - g_f32).norm() / g_f32.norm().clamp_min(1e-12)
        assert rel_l2 < 1.8e-2, f"grad rel_l2={rel_l2.item():.5f}"


def test_the_op_adds_the_term_before_rounding():
    experts = _Nf4GatedExperts(seed = 5)
    spec = NF.nf4_grouped_spec(experts.down_proj, lambda w: w.transpose(-2, -1), BF16, mode = "force")
    assert spec is not None
    offsets = torch.tensor([128, 256, 384, 512], dtype = torch.int32)
    g = torch.Generator().manual_seed(29)
    x0 = torch.randn(512, I, generator = g, dtype = BF16, requires_grad = True)
    w_f32 = _dequant_nf4_param(experts.down_proj).float().transpose(-2, -1)
    add_raw = torch.randn(512, H, generator = g, dtype = torch.float32)
    base_f32 = torch.cat(
        [x0.detach().float()[s:e] @ w_f32[idx] for idx, (s, e) in enumerate(zip([0, 128, 256, 384], offsets.tolist()))],
        dim = 0,
    )
    add0 = (add_raw * (1.5e-4 * base_f32.norm() / add_raw.norm())).to(BF16).detach().requires_grad_(True)
    y_add = NF.maybe_nf4_grouped_mm(x0, offsets, experts.down_proj, lambda w: w.transpose(-2, -1), addend = lambda: add0)
    assert y_add is not None
    y_base = NF.maybe_nf4_grouped_mm(x0.detach(), offsets, experts.down_proj, lambda w: w.transpose(-2, -1))
    term = (base_f32 + add0.detach().float()) - base_f32
    kept = ((y_add.detach().float() - y_base.float()) * term).sum() / term.square().sum()
    assert 0.90 < kept < 1.10, f"direct nf4_grouped_mm addend kept={kept.item():.4f}"
    dy = torch.randn_like(y_add)
    gx, gadd = torch.autograd.grad(y_add, (x0, add0), dy)
    assert torch.equal(gadd, dy) and gx.shape == x0.shape

    small_offsets = torch.tensor([4, 4, 10, 13], dtype = torch.int32)
    x_op = torch.randn(13, I, dtype = BF16, requires_grad = True)
    add_op = torch.randn(13, H, dtype = BF16, requires_grad = True)
    saved = (
        spec["packed"], spec["absmax"], spec["code"], spec["absmax2"], spec["code2"], spec["offset"], small_offsets,
        spec["K"], spec["N"], spec["kn_layout"], spec["blocksize"], spec["blocksize2"], spec["nested"], spec["w_dtype"],
    )
    torch.library.opcheck(torch.ops.unsloth_zoo.nf4_grouped_add_mm.default, (x_op, add_op) + saved)


@requires_target_parameters
@pytest.mark.parametrize("switch", ["env", "rollout_rounding"])
def test_the_switches_bring_the_old_order_back(switch, monkeypatch):
    nf4_mod = _Nf4GatedExperts(nested = True, seed = 3)
    dense_ref = _DenseGatedExperts(nf4_mod)
    pm = _wrap_peft_experts(nf4_mod, ("down_proj",), dense_ref, 2e-4)
    experts = pm.base_model.model.experts

    g = torch.Generator().manual_seed(23)
    x = torch.randn(M, H, generator = g, dtype = BF16)
    index = torch.arange(M * 2).remainder(E).view(M, 2)
    weights = torch.full((M, 2), 0.5, dtype = BF16)

    with torch.no_grad():
        y_fused = experts(x, index, weights)
        st = _zero_all_lora_b(experts)
        y_off = experts(x, index, weights)
        _restore_all_lora_b(st)
    fused_diffs = int((y_fused != y_off).sum())
    assert fused_diffs > 50

    if switch == "env":
        monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    else:
        monkeypatch.setitem(
            sys.modules, "unsloth.kernels.utils", types.SimpleNamespace(LORA_FUSED_PASSES = False)
        )
    with torch.no_grad():
        y_split = experts(x, index, weights)
    assert int((y_split != y_off).sum()) < fused_diffs // 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "the Triton kernel needs a card")
@pytest.mark.parametrize("rows", [64, 512, 4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_kernel_matches_a_32_bit_reference(rows, dtype):
    inner, outer = 512, 2048  # the tiles of the small shapes above need more shared memory than a card has
    param = _make_nf4_param(torch.randn(E, outer, inner, generator = torch.Generator().manual_seed(5)) * 0.08)
    preprocess = lambda w: w.transpose(-2, -1)
    spec = NF.nf4_grouped_spec(param, preprocess, dtype, mode = "force")
    spec = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in spec.items()}
    weight = _dequant_nf4_param(param).float().transpose(-2, -1).cuda()
    g = torch.Generator("cuda").manual_seed(1)
    ends = torch.tensor([rows // 4, rows // 4, rows * 3 // 4, rows], dtype = torch.int32, device = "cuda")
    x = torch.randn(rows, inner, generator = g, device = "cuda", dtype = dtype, requires_grad = True)
    base = torch.zeros(rows, outer, device = "cuda")
    for e, (lo, hi) in enumerate(zip([0, *ends.tolist()], ends.tolist())):
        base[lo:hi] = x.detach()[lo:hi].float() @ weight[e]
    term = torch.randn(rows, outer, generator = g, device = "cuda")
    term = (term * 2e-4 * base.norm() / term.norm()).to(dtype).requires_grad_(True)
    launches = NF.NF4_FUSED_STATS["launches"]
    got, without = NF.nf4_grouped_mm(x, ends, spec, term), NF.nf4_grouped_mm(x, ends, spec)
    assert NF.NF4_FUSED_STATS["launches"] == launches + 2 and not NF.FAILED_SHAPES
    want = (base + term.detach().float()).to(dtype)
    # The order of the sums may move the last bit.
    assert (got.detach().float() - want.float()).norm() <= 1.1 * (want.float() - base - term.detach().float()).norm()
    share = ((got.detach().float() - without.float()) * term.detach().float()).sum() / term.detach().float().square().sum()
    assert 0.8 < share < 1.2
    grad = torch.randn_like(got)
    dx, dterm = torch.autograd.grad(got, (x, term), grad)
    assert torch.equal(dterm, grad)
    assert torch.equal(dx, torch.autograd.grad(without, x, grad)[0])
