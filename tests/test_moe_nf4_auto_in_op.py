# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import pytest
import torch

pytest.importorskip("triton")
from unsloth_zoo.temporary_patches import moe_nf4_grouped as ng  # noqa: E402

if ng._AUTO_OP is None:
    pytest.skip("torch.library.custom_op unavailable", allow_module_level = True)

E_, K_, N_ = 4, 64, 32


def _stack(nested):
    torch.manual_seed(0)
    numel = E_ * K_ * N_
    packed = torch.randint(0, 256, (numel // 2,), dtype = torch.uint8)
    if nested:
        absmax = torch.randint(0, 256, (numel // 64,), dtype = torch.uint8)
        code2 = torch.linspace(-1, 1, 256)
        absmax2 = torch.rand(1) + 0.5
        offset = torch.tensor([0.01])
    else:
        absmax = torch.rand(numel // 64) + 0.5
        code2 = absmax2 = offset = absmax
    code = torch.linspace(-1, 1, 16)
    return packed, absmax, code, absmax2, code2, offset


@pytest.fixture
def cpu_paths(monkeypatch):
    seen = []

    def fused(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j, bs, bs2, nested, w_dtype):
        seen.append("fused")
        return ng._launch_eager(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                                bs, bs2, nested, w_dtype)

    def dequant(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j, bs, bs2, nested, w_dtype):
        seen.append("dequant")
        return ng._launch_eager(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                                bs, bs2, nested, w_dtype)

    monkeypatch.setattr(ng, "_launch", fused)
    monkeypatch.setattr(ng, "_dequant_grouped_mm", dequant)
    return seen


def _call(x, st, ends, max_rows):
    packed, absmax, code, absmax2, code2, offset = st
    nested = absmax.dtype == torch.uint8
    return ng._AUTO_OP(x, packed, absmax, code, absmax2, code2, offset, ends, K_, N_, True, 64,
                       256 if nested else 1, nested, 2, max_rows)


@pytest.mark.parametrize("nested", [True, False])
def test_branch_follows_runtime_rows(cpu_paths, nested):
    st = _stack(nested)
    for rows, want in ((8, "fused"), (16, "fused"), (17, "dequant"), (64, "dequant")):
        x = torch.randn(rows, K_)
        ends = torch.linspace(rows // E_, rows, E_).round().to(torch.int32)
        ends[-1] = rows
        cpu_paths.clear()
        y = _call(x, st, ends, 4)   # cap 4 rows per expert = 16 rows
        assert cpu_paths == [want] and y.shape == (rows, N_)


def test_backward_uses_the_same_rule(cpu_paths):
    st = _stack(True)
    for rows, want in ((12, "fused"), (40, "dequant")):
        x = torch.randn(rows, K_, requires_grad = True)
        ends = torch.tensor([rows // 4, rows // 2, 3 * rows // 4, rows], dtype = torch.int32)
        cpu_paths.clear()
        _call(x, st, ends, 4).sum().backward()
        assert cpu_paths == [want, want] and x.grad.shape == x.shape


def test_crossing_the_cap_does_not_recompile(cpu_paths):
    from torch._dynamo.testing import CompileCounter
    torch._dynamo.reset()
    st = _stack(True)
    cnt = CompileCounter()

    @torch.compile(backend = cnt, dynamic = True)
    def f(x, ends):
        return _call(x, st, ends, 4) * 2

    for rows in (8, 12, 40, 64, 9):
        x = torch.randn(rows, K_)
        ends = torch.tensor([rows // 4, rows // 2, 3 * rows // 4, rows], dtype = torch.int32)
        f(x, ends)
    assert cnt.frame_count == 1
    assert set(cpu_paths) == {"fused", "dequant"}


def test_python_side_choice_would_recompile():
    from torch._dynamo.testing import CompileCounter
    torch._dynamo.reset()
    cnt = CompileCounter()

    @torch.compile(backend = cnt, dynamic = True)
    def f(x):
        if ng.nf4_auto_fused(x.shape[0], E_):
            return x * 2
        return x * 3

    for rows in (8, 12, 2048, 4096):
        f(torch.randn(rows, K_))
    assert cnt.frame_count == 2


def test_in_op_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_IN_OP", raising = False)
    assert ng.nf4_auto_in_op() is True
    monkeypatch.setenv("UNSLOTH_MOE_NF4_AUTO_IN_OP", "0")
    assert ng.nf4_auto_in_op() is False


def test_cap_by_capability(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")   # explicit auto: the per-capability caps
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None: (8, 0))
    assert ng.nf4_auto_max_rows(cuda) == 32
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None: (8, 9))
    assert ng.nf4_auto_max_rows(cuda) == 128
    assert ng.nf4_auto_max_rows() == ng.AUTO_MAX_ROWS
    monkeypatch.setenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", "32")
    assert ng.nf4_auto_max_rows(cuda) == 32


def _cap(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None: cap)
    monkeypatch.setattr(ng, "_DEFAULT_AUTO_ROWS", {})   # restored (real cache untouched) on teardown


def test_default_mode_by_capability(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    cuda = torch.device("cuda", 0)
    assert ng.nf4_fused_mode() == "0"
    assert ng.nf4_fused_mode(torch.device("cpu")) == "0"
    for cap, mode in (((7, 5), "0"), ((8, 0), "0"), ((8, 6), "auto"), ((8, 9), "auto"), ((9, 0), "0"), ((10, 0), "0"),
                      ((12, 0), "auto"), ((12, 1), "auto")):
        _cap(monkeypatch, cap)
        assert ng.nf4_fused_mode(cuda) == mode, cap
    for cap in ((12, 0), (8, 9)):
        _cap(monkeypatch, cap)
        assert ng.nf4_auto_max_rows(cuda) == 64, cap
        assert ng.nf4_auto_fused(64 * 128, 128, cuda) and not ng.nf4_auto_fused(64 * 128 + 1, 128, cuda), cap
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: True)
    monkeypatch.setattr(ng, "_DEFAULT_AUTO_ROWS", {})
    assert ng.nf4_fused_mode(cuda) == "0"


def test_rtx_30_reads_packed_experts_for_short_batches_only(monkeypatch):
    for name in ("NF4_FUSED", "NF4_AUTO_MAX_ROWS", "DEQUANT_CHUNK_EXPERTS", "SELECTIVE_DEQUANT", "EXPERT_CACHE"):
        monkeypatch.delenv("UNSLOTH_MOE_" + name, raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (8, 6))
    cuda = torch.device("cuda", 0)
    assert ng.nf4_auto_fused(2048 * 8, 256, cuda) and not ng.nf4_auto_fused(2049 * 8, 256, cuda)
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    assert ng.nf4_fused_mode(cuda) == "0"


def test_explicit_setting_wins_over_the_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    cuda = torch.device("cuda", 0)
    _cap(monkeypatch, (12, 0))
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    assert ng.nf4_fused_mode(cuda) == "0"
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")
    assert ng.nf4_fused_mode(cuda) == "auto" and ng.nf4_auto_max_rows(cuda) == ng.AUTO_MAX_ROWS
    _cap(monkeypatch, (8, 9))
    assert ng.nf4_fused_mode(cuda) == "auto"


def test_default_auto_keeps_the_python_side_choice(monkeypatch):
    """Above the cap the default never takes the in-op dequant branch, which has no LoRA fold or kept base."""
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_IN_OP", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    calls = []
    monkeypatch.setattr(ng, "_AUTO_OP", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(ng, "nf4_grouped_spec", lambda *a, **k: calls.append("spec"))

    class Inputs:
        shape, device, dtype = (65 * 4, 8), torch.device("cuda", 0), torch.bfloat16

        def dim(self):
            return 2

    offsets = torch.zeros(4, dtype = torch.int32)
    assert ng.maybe_nf4_grouped_mm(Inputs(), offsets, None, None) is None
    assert calls == []


def test_production_caller_takes_the_default(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils as mu
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda s: True)
    monkeypatch.setattr(mu, "_expert_cache_module", lambda *a: None)
    seen = []
    monkeypatch.setattr(ng, "maybe_nf4_grouped_mm", lambda inputs, *a, **k: seen.append(inputs.shape[0]) or "fused")

    class Inputs:
        device, dtype = torch.device("cuda", 0), torch.bfloat16

        def __init__(self, rows):
            self.shape = (rows, 8)

    class NF4:
        pass

    monkeypatch.setattr(mu, "Params4bit", NF4)
    offsets = torch.zeros(4, dtype = torch.int32)

    def call(rows, source = None):
        return mu._nf4_fused_base_mm(Inputs(rows), offsets, NF4() if source is None else source, "gate_up", 8, "qwen4_moe", None)

    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    _cap(monkeypatch, (12, 0))
    assert call(64 * 4) == "fused" and seen == [256]
    assert call(64 * 4 + 1) is None and seen == [256]
    assert call(16, torch.zeros(4, 8, 8, dtype = torch.bfloat16)) is None and seen == [256]
    _cap(monkeypatch, (8, 0))
    assert call(16) is None and seen == [256]
    _cap(monkeypatch, (12, 0))
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    assert call(16) is None and seen == [256]


def test_explicit_off_never_imports_the_kernel_module(monkeypatch):
    import builtins
    from unsloth_zoo.temporary_patches import moe_utils as mu
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    real_import = builtins.__import__

    def guarded(name, *a, **k):
        if name.endswith("moe_nf4_grouped"):
            raise RuntimeError("0 active drivers")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert mu._nf4_fused_base_mm(torch.zeros(4, 8), torch.zeros(2, dtype = torch.int32), object(), "down", 8, "x", None) is None
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")
    assert mu._nf4_fused_base_mm(torch.zeros(4, 8), torch.zeros(2, dtype = torch.int32), object(), "down", 8, "x", None) is None


def test_cold_default_lookup_does_not_recompile(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    cuda = torch.device("cuda", 0)

    def step(x):
        return x * 2 if ng.nf4_fused_mode(cuda) == "auto" else x - 1

    torch._dynamo.reset()
    run = torch.compile(step, backend = backend, fullgraph = True)
    x = torch.randn(4)
    assert torch.equal(run(x), x * 2) and torch.equal(run(x), x * 2)
    assert len(frames) == 1
    torch._dynamo.reset()


@pytest.mark.parametrize("env, value", [("UNSLOTH_MOE_EXPERT_CACHE", "1"), ("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1"),
                                        ("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "4")])
def test_default_steps_aside_for_an_explicit_dequant_policy(monkeypatch, env, value):
    if env == "UNSLOTH_MOE_EXPERT_CACHE" and ng._parse_expert_cache_mode is None:
        pytest.skip(reason = "expert cache module not importable in this build, so UNSLOTH_MOE_EXPERT_CACHE is inert")
    for name in ("UNSLOTH_MOE_NF4_FUSED", "UNSLOTH_MOE_EXPERT_CACHE", "UNSLOTH_MOE_SELECTIVE_DEQUANT",
                 "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    cuda = torch.device("cuda", 0)
    assert ng.nf4_fused_mode(cuda) == "auto"
    monkeypatch.setenv(env, value)
    assert ng.nf4_fused_mode(cuda) == "0"
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")
    assert ng.nf4_fused_mode(cuda) == "auto"


@pytest.mark.parametrize("traced", ["0", "1"])
def test_compiled_default_ignores_an_expert_cache_it_cannot_reach(monkeypatch, traced):
    if ng._parse_expert_cache_mode is None:
        pytest.skip(reason = "expert cache module not importable in this build, so UNSLOTH_MOE_EXPERT_CACHE is inert")
    for name in ("UNSLOTH_MOE_NF4_FUSED", "UNSLOTH_MOE_SELECTIVE_DEQUANT", "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE_TRACED", traced)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    cuda = torch.device("cuda", 0)
    assert ng.nf4_fused_mode(cuda) == "0"

    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    def step(x):
        return x * 2 if ng.nf4_fused_mode(cuda) == "auto" else x - 1

    torch._dynamo.reset()
    run = torch.compile(step, backend = backend, fullgraph = True)
    x = torch.randn(4)
    want = x - 1 if traced == "1" else x * 2
    assert torch.equal(run(x), want)
    assert len(frames) == 1
    torch._dynamo.reset()


def test_fp4_stacks_skip_the_nf4_row_cap(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils as mu
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda s: True)
    monkeypatch.setattr(mu, "_expert_cache_module", lambda *a: None)
    _cap(monkeypatch, (12, 0))
    asked = []
    monkeypatch.setattr(ng, "nf4_auto_fused", lambda *a: asked.append(a) or True)
    monkeypatch.setattr(ng, "maybe_nf4_grouped_mm", lambda *a, **k: "fused")

    class QS:
        quant_type = "fp4"

    class FP4:
        quant_state = QS()

    monkeypatch.setattr(mu, "Params4bit", FP4)

    class Inputs:
        device, dtype, shape = torch.device("cuda", 0), torch.bfloat16, (16, 8)

    assert mu._nf4_fused_base_mm(Inputs(), torch.zeros(4, dtype = torch.int32), FP4(), "gate_up", 8, "x", None) is None
    assert asked == []


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("room, launches", [("64", 2), ("0", 3)])
def test_an_eager_replay_takes_the_first_pass_product(monkeypatch, lora, room, launches):
    from unsloth_zoo import gradient_checkpointing as gc
    from unsloth_zoo.temporary_patches import moe_gc_keep_base as kb

    calls = []
    monkeypatch.setattr(ng, "_launch", lambda *a, **k: calls.append(1) or ng._launch_eager(*a, **k))
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", room)
    names = ("packed", "absmax", "code", "absmax2", "code2", "offset")
    spec = dict(zip(names, _stack(True)), K = K_, N = N_, kn_layout = True, blocksize = 64, blocksize2 = 256, nested = True, w_dtype = 1)
    ends = torch.tensor([3, 3, 9, 16], dtype = torch.int32)
    route = torch.zeros(16, 1, dtype = torch.int64)
    module, scale = torch.nn.Module().train(), torch.full((1,), 0.5, requires_grad = True)

    def layer(x, keep = True):
        gc._moe_checkpoint_route_impl(route, route.float(), torch.is_grad_enabled())   # as every MoE call does
        slot = kb.keep_base_slot(module) if keep else None
        return ng.nf4_grouped_mm(x, ends, spec, x[:, :N_].float() * scale if lora else None, slot, "down") * 2

    x = torch.randn(16, K_, dtype = torch.bfloat16, requires_grad = True)
    want = layer(x, False)
    leaves = (x, scale) if lora else (x,)
    grads = torch.autograd.grad(want.float().square().sum(), leaves)
    calls.clear()
    y = gc.Unsloth_Gradient_Checkpointer.apply(layer, x)
    y.float().square().sum().backward()
    assert torch.equal(y, want) and len(calls) == launches
    assert all(torch.equal(leaf.grad, grad) for leaf, grad in zip(leaves, grads))


def _packed(E, rows, cols, generator):
    from bitsandbytes.nn import Params4bit
    param = Params4bit(torch.randn(E * rows, cols, generator = generator) * cols ** -0.5, requires_grad = False,
                       quant_type = "nf4", quant_storage = torch.uint8).to("cpu")
    if param.quant_state is None:
        pytest.skip("this bitsandbytes does not quantize on the CPU")
    param._original_shape, param.quant_state.dtype = torch.Size((E, rows, cols)), torch.bfloat16
    return param


def test_every_layer_of_a_chain_reuses_its_products(monkeypatch):
    pytest.importorskip("bitsandbytes")
    from unsloth_zoo import gradient_checkpointing as gc
    from unsloth_zoo.temporary_patches import moe_gc_keep_base as kb
    from unsloth_zoo.temporary_patches import moe_utils as mu

    calls = []
    monkeypatch.setattr(ng, "_device_ok", lambda *a: True)
    monkeypatch.setattr(ng, "_launch", lambda *a, **k: calls.append(1) or ng._launch_eager(*a, **k))
    monkeypatch.setattr(mu, "_check_torch_grouped_mm_supported", lambda *a, **k: True)
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "1")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "64")
    E, H, W, R, layers, g = 6, 64, 48, 8, 5, torch.Generator().manual_seed(0)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.Module()
            self.experts.num_experts, self.experts.act_fn = E, torch.nn.SiLU()
            self.experts.gate_up_proj, self.experts.down_proj = _packed(E, 2 * W, H, g), _packed(E, H, W, g)
            sizes = ((H, R), (R, 2 * W), (W, R), (R, H))
            self.lora = torch.nn.ParameterList([torch.randn(E, *size, generator = g) * 0.05 for size in sizes])

        def forward(self, x):
            weights, index = x[:, :E].float().softmax(-1).topk(2, -1)
            index, weights = gc.moe_checkpoint_routing(self.experts, index, weights.to(x.dtype))
            for name, (a, b) in (("gate_up_proj", self.lora[:2]), ("down_proj", self.lora[2:])):
                setattr(self.experts, mu.moe_lora_stash_name(name), (a, b, 2.0))
            return x + mu.forward_native_grouped_mm(self.experts, x, index, weights)

    model = torch.nn.ModuleList([Layer() for _ in range(layers)]).train()
    x0, runs = torch.randn(20, H, generator = g).to(torch.bfloat16), []
    for keep, launches in (("0", 6), ("1", 4)):   # per layer: two products in each pass, two input gradients
        monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", keep)
        calls.clear()
        model.zero_grad(set_to_none = True)
        x = h = x0.clone().requires_grad_(True)
        for layer in model:
            h = gc.Unsloth_Gradient_Checkpointer.apply(layer, h)
        h.float().square().mean().backward()
        assert len(calls) == launches * layers
        runs.append([h.detach(), x.grad] + [p.grad for p in model.parameters() if p.requires_grad])
    assert len(runs[0]) == 2 + 4 * layers and all(torch.equal(a, b) for a, b in zip(*runs))
    assert kb.kept_base_bytes() == 0
