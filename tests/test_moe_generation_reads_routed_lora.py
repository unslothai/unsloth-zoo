# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A generated token visits a few experts of a layer: only their LoRA factors are rebuilt, with the same output."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

peft = pytest.importorskip("peft")
try:
    from peft.tuners.lora.layer import ParamWrapper
except ImportError:
    pytest.skip("this PEFT has no parameter targets", allow_module_level = True)

from unsloth_zoo.temporary_patches import moe_utils as mu

grouped = pytest.mark.skipif(not hasattr(torch, "_grouped_mm"), reason = "torch._grouped_mm")

E, H, I, R, K = 16, 32, 24, 4, 2


class Experts(nn.Module):
    forward_impl = staticmethod(mu.forward_native_grouped_mm)

    def __init__(self, transposed):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn = E, H, I, F.silu
        shapes = ((E, H, 2 * I), (E, I, H)) if transposed else ((E, 2 * I, H), (E, H, I))
        self.gate_up_proj, self.down_proj = (nn.Parameter(torch.randn(s) * 0.1) for s in shapes)
        if transposed:
            self.is_transposed = True

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return self.forward_impl(self, hidden_states, top_k_index, top_k_weights)


class Model(nn.Module):
    def __init__(self, transposed = False):
        super().__init__()
        self.experts = Experts(transposed)

    def forward(self, x, index, weights):
        return self.experts(x, index, weights)


def _peft_model(transposed = False, adapters = ("default",), B = True):
    torch.manual_seed(0)
    model = Model(transposed)
    config = peft.LoraConfig(r = R, lora_alpha = 2 * R, target_modules = [], target_parameters = [
        "experts.gate_up_proj", "experts.down_proj"])
    model = peft.get_peft_model(model, config)
    if B:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.normal_(0, 0.1)
    return model


def _batch(tokens, k = K, seed = 1):
    g = torch.Generator().manual_seed(seed)
    index = torch.stack([torch.randperm(E, generator = g)[:k] for _ in range(tokens)])
    return torch.randn(tokens, H, generator = g), index, torch.rand(tokens, k, generator = g)


@pytest.fixture(autouse = True)
def native_forward(monkeypatch):
    mu.patch_param_wrapper_for_moe()
    monkeypatch.setattr(ParamWrapper, "forward", mu._patched_param_wrapper_forward)   # not the compile cache's copy
    monkeypatch.setattr(mu, "_check_torch_grouped_mm_supported", lambda *a: True)


@pytest.fixture
def graph_step():
    from unsloth_zoo.decode_graph_state import graph_decode_step, graph_generate
    with graph_generate(), graph_decode_step():
        yield


@pytest.fixture
def built(monkeypatch):
    """How many experts' factors each extraction builds."""
    seen, real = [], mu.extract_moe_lora_weights_for_grouped_mm

    def spy(wrapper, A, B, scaling, num_experts, **kw):
        seen.append(num_experts)
        return real(wrapper, A, B, scaling, num_experts, **kw)

    monkeypatch.setattr(mu, "extract_moe_lora_weights_for_grouped_mm", spy)
    return seen


@pytest.mark.parametrize("impl", [pytest.param("forward_native_grouped_mm", marks = grouped), "forward_native_moe_loop"])
@pytest.mark.parametrize("layout", ["rank_major", "grouped_by_expert"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("square", [False, True])
def test_a_token_gets_the_output_of_the_whole_stacks(monkeypatch, graph_step, built, impl, layout, transposed, square):
    if square:
        monkeypatch.setitem(globals(), "I", H // 2)     # gate_up maps H to H: only PEFT's flags say which factor is first
    monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", layout)
    monkeypatch.setattr(Experts, "forward_impl", staticmethod(getattr(mu, impl)))
    model = _peft_model(transposed)
    batch = _batch(2)
    model(*batch)                           # the first call measures whether the forward applies a LoRA itself
    built.clear()
    want = model(*batch).detach()           # gradients on: the whole stacks
    assert built == [E] * 2
    with torch.no_grad():
        built.clear()
        got = model(*batch)
        routed = 2 * K if impl == "forward_native_grouped_mm" else len(set(batch[1].flatten().tolist()))
        assert built == [routed] * 2
        with model.disable_adapter():
            assert not torch.allclose(model(*batch), want, rtol = 1e-2)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)


@grouped
def test_long_prompts_single_rows_and_other_readers_see_the_whole_stacks(graph_step, built):
    model = _peft_model()
    for tokens, k in ((E, K), (1, 1)):
        batch = _batch(tokens, k)
        want = model(*batch).detach()
        with torch.no_grad():
            built.clear()
            torch.testing.assert_close(model(*batch), want, rtol = 1e-5, atol = 1e-6)
            assert built == [E] * 2


def test_the_wrapper_builds_the_stacks_itself_for_batches_that_need_them_all():
    from types import SimpleNamespace as N
    from unsloth_zoo.decode_graph_state import graph_decode_step, graph_generate
    from unsloth_zoo.packed_experts import quantize_experts_nvfp4
    rows = torch.randn(E, 32, 32)
    stacks = dict(packed = quantize_experts_nvfp4(rows), dense = nn.Parameter(rows), nf4 = nn.Parameter(rows))
    stacks["nf4"].quant_state = N(shape = rows.shape)
    card, cpu = (N(device = torch.device(d)) for d in ("cuda", "cpu"))
    ask = lambda kind, n, x = card: mu._generation_lora_pays(N(num_experts = E, down_proj = stacks[kind]), "down_proj", x, (torch.zeros(1, n),), {})
    lazy = lambda kind, **kw: [n for n in range(3 * E) if ask(kind, n, **kw)]
    assert lazy("packed") == list(range(2, E // 3 + 1)) and lazy("dense") == lazy("nf4") == list(range(2, E + 1))
    assert lazy("dense", x = cpu) == list(range(3 * E))
    with graph_generate(), graph_decode_step():
        assert lazy("packed") == list(range(2, E)) and lazy("dense") == lazy("nf4") == list(range(2, E + 1))


def test_outside_a_cuda_graph_only_small_batches_of_packed_stacks_read_the_routed_rows():
    from types import SimpleNamespace as N
    from unsloth_zoo.decode_graph_state import graph_decode_step, graph_generate
    from unsloth_zoo.packed_experts import quantize_experts_nvfp4
    rows, lora = torch.randn(E, 32, 32), N(add_rows = None)
    dense, packed = (N(num_experts = E, down_proj = N(base_layer = p)) for p in (nn.Parameter(rows), quantize_experts_nvfp4(rows)))
    ask = lambda stack, n, **kw: mu._lora_by_routed_rows(lora, n, stack, "down_proj", **kw)
    assert [n for n in range(2 * E) if ask(packed, n)] == list(range(2, E // 3 + 1)) and not any(ask(dense, n) for n in range(2 * E))
    with graph_generate(), graph_decode_step():
        assert all([n for n in range(2 * E) if ask(stack, n)] == list(range(2, E)) for stack in (dense, packed))
        assert not ask(packed, 4, checkpoint_call = object())


@grouped
def test_two_active_adapters_add_up(graph_step):
    model = _peft_model()
    try:
        model.add_adapter("second", peft.LoraConfig(r = R, lora_alpha = R, target_modules = [], target_parameters = [
            "experts.gate_up_proj", "experts.down_proj"]))
    except ValueError as error:
        pytest.skip(str(error))     # older PEFT: one adapter with parameter targets
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.normal_(0, 0.1)
    model.base_model.set_adapter(["default", "second"])
    batch = _batch(3)
    want = model(*batch).detach()
    with torch.no_grad():
        torch.testing.assert_close(model(*batch), want, rtol = 1e-5, atol = 1e-6)


@grouped
def test_the_compiled_token(graph_step, built):
    # bf16: some torch releases trace torch._grouped_mm for 16-bit operands only.
    model = _peft_model().to(torch.bfloat16)
    batch, other = ((x.to(torch.bfloat16), index, w.to(torch.bfloat16)) for x, index, w in (_batch(3), _batch(3, seed = 5)))
    with torch.no_grad():
        want = model(*batch)
        built.clear()
        compiled = torch.compile(model.base_model.model, backend = "aot_eager", fullgraph = True)
        torch.testing.assert_close(compiled(*batch), want)
        torch.testing.assert_close(compiled(*other), model(*other))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks = pytest.mark.skipif(not torch.cuda.is_available(), reason = "no GPU"))])
@pytest.mark.parametrize("rank_major", [True, False])
@pytest.mark.parametrize("reversed_factors", [False, True])
@pytest.mark.parametrize("rank, dtype", [(1, torch.bfloat16), (5, torch.float32), (16, torch.bfloat16), (32, torch.float16)])
def test_the_kernels_read_the_stored_factors(monkeypatch, device, rank_major, reversed_factors, rank, dtype):
    from unsloth_zoo.temporary_patches import moe_routed_lora as RL
    if device == "cpu":     # the same strides, summed by torch
        monkeypatch.setattr(RL, "_impl", RL._torch_run)
        monkeypatch.setattr(RL, "moe_triton_kernels_available", lambda d: True)
        monkeypatch.setattr(RL, "triton", True)
    g = torch.Generator().manual_seed(rank)
    N_IN, N_OUT, M = 300, 520, 11
    x, base = (torch.randn(M, n, generator = g).to(device, dtype) for n in (N_IN, N_OUT))
    e = torch.randint(0, E, (M,), generator = g).to(device)
    first, second = torch.randn(E, N_IN, rank, generator = g), torch.randn(E, rank, N_OUT, generator = g)
    rows, cols = (second, first.transpose(1, 2)) if reversed_factors else (first.transpose(1, 2), second)   # [E, r, width]
    A = rows.reshape(E * rank, -1).to(device)
    B = (cols.transpose(0, 1) if rank_major else cols).reshape(E * rank, -1).t().contiguous().to(device)
    args = (base, x if device == "cuda" else _AsCuda(x), e, A, B, E, 0.5, rank_major, not reversed_factors)
    before = dict(RL.ROUTED_LORA_STATS)
    with torch.no_grad():
        out = RL.routed_lora_add(*args)
    want = base.double().cpu() + 0.5 * torch.einsum("mi,mir,mrn->mn", x.double().cpu(), first.double()[e.cpu()], second.double()[e.cpu()])
    assert out.dtype == dtype and (out.double().cpu() - want).norm() <= {torch.float32: 1e-5, torch.float16: 1e-3}.get(dtype, 5e-3) * want.norm()
    assert RL.ROUTED_LORA_STATS["kernel" if device == "cuda" else "fallback"] == before["kernel" if device == "cuda" else "fallback"] + 1
    with torch.no_grad():
        alone = RL.routed_lora_add(None, *args[1:])
    want -= base.double().cpu()
    assert alone.dtype == dtype and (alone.double().cpu() - want).norm() <= {torch.float32: 1e-5, torch.float16: 1e-3}.get(dtype, 5e-3) * want.norm()
    assert RL.routed_lora_add(*args) is None        # gradients recorded: not here


@pytest.mark.parametrize("layout", ["rank_major", "grouped_by_expert"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("square", [False, True])
def test_the_routed_kernels_get_views_of_the_stored_factors(monkeypatch, layout, transposed, square):
    if square:
        monkeypatch.setitem(globals(), "I", H // 2)
    from unsloth_zoo.temporary_patches import moe_routed
    monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", layout)
    model = _peft_model(transposed)
    seen = {}

    def read(experts, *batch):
        seen["views"] = moe_routed._stash_lora(experts, H, 2 * I)
        return batch[0]

    monkeypatch.setattr(Experts, "forward_impl", staticmethod(read))
    with torch.no_grad():
        model(*_batch(3))                   # the first call measures whether the forward applies a LoRA itself
        model(*_batch(3))
    stored = {p.untyped_storage().data_ptr() for n, p in model.named_parameters() if "lora_" in n}
    wrappers = {m.parameter_name: m for m in model.modules() if isinstance(m, ParamWrapper)}
    for name, (first, second, scaling, experts) in zip(("gate_up_proj", "down_proj"), seen["views"]):
        whole = mu._extract_lora_from_wrapper(wrappers[name], "default")
        assert torch.equal(first, whole[0]) and torch.equal(second, whole[1]) and (scaling, experts) == tuple(whole[2:])
        assert {first.untyped_storage().data_ptr(), second.untyped_storage().data_ptr()} <= stored


def _share_kept(fmt, compiled, bf16_base, device):
    """How much of a LoRA of 0.02% of the product is left in the bf16 output, seen along the exact delta."""
    from unsloth_zoo import packed_experts as pe
    from unsloth_zoo.temporary_patches import moe_routed_lora as RL
    g, dtype, rank, M, N, K = torch.Generator().manual_seed(0), torch.bfloat16, 8, 64, 2048, 256
    rows = torch.randn(E, N, K, generator = g) * 0.02
    x, e = torch.randn(M, K, generator = g).to(device, dtype), torch.randint(0, E, (M,), generator = g).sort()[0].to(device)
    counts = torch.bincount(e, minlength = E).to(torch.int32)
    offsets = counts.cumsum(0, dtype = torch.int32)
    if fmt == "dense":
        source = nn.Parameter(rows.transpose(1, 2).contiguous().to(device, dtype), requires_grad = False)
        weight, given = source.data, dict(source = source, weight_provider = lambda: source.data)
    else:
        param = getattr(pe, "quantize_experts_" + fmt)(rows.to(device), dtype)
        weight, given = param.dequantize(dtype, transpose = True), dict(layout = (param, True))
    A, B = torch.randn(E * rank, K, generator = g).to(device), torch.randn(N, E * rank, generator = g).to(device)
    routed = weight.double()[e]
    want = torch.einsum("mk,mkn->mn", x.double(), routed)
    first, second = A.view(E, rank, K).double()[e], B.view(N, rank, E).permute(2, 1, 0).double()[e]
    delta = torch.einsum("mk,mrk,mrn->mn", x.double(), first, second)
    scale = float(2e-4 * want.norm() / delta.norm())
    delta *= scale

    def token(x, offsets, counts, e, A, B):
        base = want.to(torch.float32) if device == "cpu" else RL.routed_base_fp32(x, offsets, counts, **given)
        if bf16_base:
            base = base.to(dtype)
        return base, RL.routed_lora_add(base, x, e, A, B, E, scale, True, True)

    if compiled:
        token = torch.compile(token, backend = "aot_eager", fullgraph = True)
    with torch.no_grad():
        base, out = token(x if device == "cuda" else _AsCuda(x), offsets, counts, e, A, B)
    assert out.dtype == dtype and (base.double() - want).norm() < (1e-2 if bf16_base else 1e-4) * want.norm()
    return float(((out.double() - want.to(dtype).double()) * delta).sum() / (delta * delta).sum())


def test_a_small_lora_needs_the_unrounded_base(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_routed_lora as RL
    monkeypatch.setattr(RL, "_impl", RL._torch_run)
    monkeypatch.setattr(RL, "moe_triton_kernels_available", lambda d: True)
    monkeypatch.setattr(RL, "triton", True)
    assert _share_kept("dense", False, True, "cpu") < 0.3
    assert _share_kept("dense", False, False, "cpu") > 0.9


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation = False)), reason = "no bf16 GPU")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("fmt", ["dense", "nvfp4", "mxfp8", "mxfp4", "fp8_block"])
def test_a_small_lora_survives_every_format(fmt, compiled):
    assert _share_kept(fmt, compiled, True, "cuda") < 0.3
    assert _share_kept(fmt, compiled, False, "cuda") > 0.9


class _AsCuda(torch.Tensor):
    is_cuda = True

    def __new__(cls, x):
        return x.as_subclass(cls)


@grouped
@pytest.mark.parametrize("name", ["gate_up_proj", "down_proj"])
def test_a_small_lora_on_gguf_experts_is_added_before_the_product_is_rounded(name, monkeypatch):
    GgufExpertParam = pytest.importorskip("unsloth.models.gguf_packed").GgufExpertParam
    from unsloth_zoo.gguf_kernels import GGMLType, dequantize_reference
    from unsloth_zoo.gguf_kernels.testing import random_packed

    experts, width, many = Experts(False), 256, 64
    experts.num_experts, experts.hidden_dim, experts.intermediate_dim = many, width, width
    dense = {}
    for i, (key, rows) in enumerate((("gate_up_proj", 2 * width), ("down_proj", width))):
        blocks = random_packed(GGMLType.Q8_0, many * rows, width, seed = i, special = False).reshape(many, rows, -1)
        setattr(experts, key, GgufExpertParam(blocks, ggml_type = int(GGMLType.Q8_0), packed_cols = width, packed_dtype = torch.bfloat16))
        dense[key] = dequantize_reference(blocks, GGMLType.Q8_0, (many, rows, width), torch.float32)
    holder = nn.Module()
    holder.experts = experts
    model = peft.get_peft_model(holder, peft.LoraConfig(
        r = R, lora_alpha = R, target_modules = [], target_parameters = [f"experts.{name}"]), autocast_adapter_dtype = False)
    wrapper = model.base_model.model.experts
    A, B = wrapper.lora_A["default"].weight, wrapper.lora_B["default"].weight
    torch.manual_seed(0)
    x = torch.randn(4, width).bfloat16()
    index, weights = torch.stack([torch.randperm(many)[:K] for _ in range(4)]), torch.full((4, K), 1 / K).bfloat16()
    seen, real = [], mu._mxfp4_base_grouped_mm

    def spy(inputs, offsets, counts, provider, recompute, layout, addend = None):
        seen.append((inputs, counts, addend))
        return real(inputs, offsets, counts, provider, recompute, layout, addend)

    monkeypatch.setattr(mu, "_mxfp4_base_grouped_mm", spy)
    with torch.no_grad():
        A.normal_()
        B.normal_()
        B.mul_(2e-4 * dense[name].norm() / wrapper.get_delta_weight("default").float().norm())
        wrapper(x, index, weights)
        inputs, counts, addend = seen[-2 if name == "gate_up_proj" else -1]
        delta = wrapper.get_delta_weight("default").float()
        delta = delta if delta.shape == dense[name].shape else delta.transpose(1, 2)
        ids = torch.arange(many).repeat_interleave(counts)
        want = torch.einsum("mk,mnk->mn", inputs.float(), delta[ids])
    assert seen[-1 if name == "gate_up_proj" else -2][2] is None
    assert (addend.float() - want).norm() < 0.02 * want.norm()
    seen.clear()
    monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    with torch.no_grad():
        wrapper(x, index, weights)
    assert seen and all(call[2] is None for call in seen)
