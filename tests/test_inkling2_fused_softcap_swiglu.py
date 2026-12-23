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

"""Inkling 2's softcapped SwiGLU on the fused MoE SwiGLU kernel: the eager references match transformers' module bit
for bit (CPU), only an untouched stock activation is routed there, and on CUDA the kernel reproduces the eager
_apply_own_gate path bit for bit, forward and backward."""

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")

from unsloth_zoo.temporary_patches import moe_fused_swiglu as sw  # noqa: E402
from unsloth_zoo.temporary_patches import moe_utils  # noqa: E402
from unsloth_zoo.temporary_patches.inkling2 import patch_inkling2_moe_experts  # noqa: E402

GATE_CAP, UP_CAP = 4.0, 25.0


def _layout():
    """(activation class, softcap class, cap attribute). transformers 5.28 uses its shared SiTU / softcap activations,
    `up_softcap` beside `act_fn`, before that Inkling 2 had its own SwiGLU module holding both caps."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

    if hasattr(modeling, "Inkling2LoopSoftcappedSwiGLU"):
        return modeling.Inkling2LoopSoftcappedSwiGLU, modeling.Inkling2LoopSoftcap, "softcap"
    from transformers.activations import SiTUActivation, SoftcapActivation

    return SiTUActivation, SoftcapActivation, "beta"


def _caps(experts):
    """The modules holding the gate and up caps."""
    act = experts.act_fn
    return getattr(act, "gate_softcap", act), getattr(act, "up_softcap", None) or experts.up_softcap


SHARED_ACTIVATIONS = _layout()[2] == "beta"
own_classes = pytest.mark.skipif(
    SHARED_ACTIVATIONS, reason = "the compiled cache does not copy transformers' shared activation classes"
)


def _experts(loop, dtype = torch.float32, inter = 48):
    if loop:
        from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig as Cfg
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts as Experts
    else:
        from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig as Cfg
        from transformers.models.inkling2.modeling_inkling2 import Inkling2Experts as Experts
    cfg = Cfg(hidden_size = 32, moe_intermediate_size = inter, n_routed_experts = 4, num_experts_per_tok = 2,
              num_hidden_layers = 6, mlp_gate_softcap = GATE_CAP, mlp_up_softcap = UP_CAP)  # fmt: skip
    return Experts(cfg).to(dtype)


def _bits_equal(a, b):
    return sw._bits_equal(a, b)


def _eager_own_gate(experts, gate_up):
    # What _apply_own_gate ran before: fp32-reference experts call _apply_gate on fp32 and round once.
    return experts._apply_gate(gate_up.float()).to(gate_up.dtype)


def _gate_up(dtype, rows = 37, inter = 48, scale = 6.0, device = "cpu"):
    g = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, 2 * inter, generator = g) * scale
    x[0, :8] = torch.tensor([0.0, -0.0, GATE_CAP, -GATE_CAP, UP_CAP, -UP_CAP, 1e4, -1e4])
    return x.to(dtype).to(device)


@pytest.mark.parametrize("loop", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_references_match_transformers_module_bitwise(loop, dtype):
    experts = _experts(loop)
    x = _gate_up(dtype)
    grad = (torch.randn(x.shape[0], x.shape[1] // 2, generator = torch.Generator().manual_seed(7)) * 0.3).to(dtype)

    xe = x.clone().requires_grad_()
    ye = _eager_own_gate(experts, xe)
    (ge,) = torch.autograd.grad(ye, xe, grad)

    yr = sw.moe_swiglu_reference(x, sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP)
    gr = sw.moe_swiglu_backward_reference(grad, x, sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP)
    assert _bits_equal(ye, yr)
    assert _bits_equal(ge, gr)


def test_backward_reference_is_differentiable():
    # create_graph=True replays the reference; it must stay on the graph.
    x = _gate_up(torch.float32, rows = 5).requires_grad_()
    grad = torch.randn(5, 48, requires_grad = True)
    d = sw.moe_swiglu_backward_reference(grad, x, sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP)
    assert d.requires_grad
    (gg,) = torch.autograd.grad(d.sum(), grad)
    assert torch.isfinite(gg).all()


@pytest.mark.parametrize("loop", [True, False])
def test_caps_read_from_stock_activation(loop):
    patch_inkling2_moe_experts()
    experts = _experts(loop)
    assert moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)


def test_caps_declined_when_activation_is_changed():
    experts = _experts(True)
    act = experts.act_fn

    act.forward = lambda *args: args[0]
    assert moe_utils._inkling2_softcap_caps(experts) is None
    del act.forward

    handle = act.register_forward_hook(lambda m, i, o: o)
    assert moe_utils._inkling2_softcap_caps(experts) is None
    handle.remove()

    handle = _caps(experts)[0].register_forward_pre_hook(lambda m, i: None)
    assert moe_utils._inkling2_softcap_caps(experts) is None
    handle.remove()

    experts._apply_gate = lambda gate_up: gate_up
    assert moe_utils._inkling2_softcap_caps(experts) is None
    del experts._apply_gate

    handle = torch.nn.modules.module.register_module_forward_hook(lambda m, i, o: o)
    try:
        assert moe_utils._inkling2_softcap_caps(experts) is None
    finally:
        handle.remove()

    assert moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)


def test_subclass_with_own_apply_gate_is_declined():
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

    class Custom(Inkling2LoopExperts):
        def _apply_gate(self, gate_up):
            gate, up = gate_up.chunk(2, dim = -1)
            return gate * up

    experts = _experts(True)
    experts.__class__ = Custom
    assert moe_utils._inkling2_softcap_caps(experts) is None


def test_caps_declined_with_backward_hooks_or_non_finite_cap():
    experts = _experts(True)
    act = experts.act_fn

    handle = _caps(experts)[1].register_full_backward_hook(lambda m, gi, go: None)
    assert moe_utils._inkling2_softcap_caps(experts) is None
    handle.remove()

    handle = act.register_full_backward_pre_hook(lambda m, go: None)
    assert moe_utils._inkling2_softcap_caps(experts) is None
    handle.remove()

    handle = torch.nn.modules.module.register_module_full_backward_hook(lambda m, gi, go: None)
    try:
        assert moe_utils._inkling2_softcap_caps(experts) is None
    finally:
        handle.remove()

    setattr(_caps(experts)[0], _layout()[2], float("nan"))
    assert moe_utils._inkling2_softcap_caps(experts) is None
    setattr(_caps(experts)[0], _layout()[2], GATE_CAP)
    assert moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gate_probe_rejects_a_changed_formula(dtype, monkeypatch):
    # A class level patch keeps the class identity (the source check passes): the output probe catches it.
    _, Softcap, cap_attr = _layout()
    experts = _experts(True)
    x = _gate_up(dtype)
    moe_utils._INKLING2_PROBE.clear()
    assert moe_utils._inkling2_gate_probe(experts, x, (GATE_CAP, UP_CAP))

    # No cache clear: patching after warmup must still be seen.
    monkeypatch.setattr(Softcap, "forward", lambda self, h: torch.tanh(h) * getattr(self, cap_attr))
    try:
        assert not moe_utils._inkling2_gate_probe(experts, x, (GATE_CAP, UP_CAP))
    finally:
        moe_utils._INKLING2_PROBE.clear()


def test_cpu_keeps_the_eager_activation():
    patch_inkling2_moe_experts()
    experts = _experts(True)
    x = _gate_up(torch.float32)
    before = list(sw.FUSED_SWIGLU_CALLS)
    assert _bits_equal(moe_utils._apply_own_gate(experts, x), _eager_own_gate(experts, x))
    assert sw.FUSED_SWIGLU_CALLS == before


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or sw.triton is None,
    reason = "NVIDIA CUDA + Triton required",
)


def _cuda_dtypes():
    out = [torch.float16, torch.float32]
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        out.append(torch.bfloat16)
    return out


@cuda
@pytest.mark.parametrize("loop", [True, False])
@pytest.mark.parametrize("dtype", _cuda_dtypes())
@pytest.mark.parametrize("rows", [1, 37, 1456])
def test_fused_own_gate_bitwise_vs_eager(loop, dtype, rows):
    patch_inkling2_moe_experts()
    inter = 1152 if rows == 1456 else 48
    experts = _experts(loop, inter = inter).cuda()
    assert sw.fused_swiglu_self_check(torch.device("cuda"), dtype, sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP)
    x = _gate_up(dtype, rows = rows, inter = inter, device = "cuda")
    grad = (torch.randn(rows, inter, device = "cuda") * 0.05).to(dtype)

    xe = x.clone().requires_grad_()
    ye = _eager_own_gate(experts, xe)
    (ge,) = torch.autograd.grad(ye, xe, grad)

    calls = list(sw.FUSED_SWIGLU_CALLS)
    xf = x.clone().requires_grad_()
    yf = moe_utils._apply_own_gate(experts, xf)
    (gf,) = torch.autograd.grad(yf, xf, grad)
    assert sw.FUSED_SWIGLU_CALLS[0] == calls[0] + 1 and sw.FUSED_SWIGLU_CALLS[1] == calls[1] + 1
    assert _bits_equal(ye, yf)
    assert _bits_equal(ge, gf)


@cuda
def test_fused_reads_a_row_strided_view():
    # The grouped GEMM's gate_up can be a row slice of a wider buffer.
    patch_inkling2_moe_experts()
    experts = _experts(True).cuda()
    wide = _gate_up(torch.float16, rows = 64, inter = 56, device = "cuda")
    x = wide[:, :96]
    assert not x.is_contiguous()
    assert _bits_equal(moe_utils._apply_own_gate(experts, x), _eager_own_gate(experts, x))


@cuda
def test_disabled_env_keeps_the_eager_activation(monkeypatch):
    patch_inkling2_moe_experts()
    experts = _experts(True).cuda()
    monkeypatch.setenv("UNSLOTH_MOE_FUSED_SWIGLU", "0")
    sw.refresh_fused_swiglu_enabled()
    try:
        x = _gate_up(torch.float16, device = "cuda")
        before = list(sw.FUSED_SWIGLU_CALLS)
        assert _bits_equal(moe_utils._apply_own_gate(experts, x), _eager_own_gate(experts, x))
        assert sw.FUSED_SWIGLU_CALLS == before
    finally:
        monkeypatch.delenv("UNSLOTH_MOE_FUSED_SWIGLU")
        sw.refresh_fused_swiglu_enabled()


_CACHE_MODULE = '''
import torch
from torch import nn
from unsloth_zoo.temporary_patches.utils import torch_compiler_disable_unless_decode, torch_compile_with_fallback


{softcap_decorator}
def Inkling2LoopSoftcap_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return torch.tanh(hidden_states / self.softcap) * self.softcap


class Inkling2LoopSoftcap(nn.Module):
    def __init__(self, softcap: float):
        super().__init__()
        self.softcap = softcap

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopSoftcap_forward(self, hidden_states=hidden_states)


@torch_compiler_disable_unless_decode
def Inkling2LoopSoftcappedSwiGLU_forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return (self.gate_softcap(gate) * torch.sigmoid(gate) * self.up_softcap(up)).to(input_dtype){tweak}


class Inkling2LoopSoftcappedSwiGLU(nn.Module):
    def __init__(self, gate_cap, up_cap):
        super().__init__()
        self.gate_softcap = Inkling2LoopSoftcap(gate_cap)
        self.up_softcap = Inkling2LoopSoftcap(up_cap)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopSoftcappedSwiGLU_forward(self, gate=gate, up=up)
'''


def _cache_module(tmp_path, name, tweak = "", softcap_decorator = "@torch_compiler_disable_unless_decode"):
    import importlib.util

    path = tmp_path / f"{name}.py"
    path.write_text(_CACHE_MODULE.replace("{tweak}", tweak).replace("{softcap_decorator}", softcap_decorator))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@own_classes
@pytest.mark.parametrize("tweak, routed", [("", True), (" * 2", False)])
def test_compiled_cache_copy_is_recognised_only_when_unchanged(tmp_path, tweak, routed):
    # Unsloth's compiled module cache re-emits the classes; forward delegates to `<Class>_forward` of the same source.
    module = _cache_module(tmp_path, f"unsloth_compiled_module_inkling2_loop_test_{int(routed)}", tweak)
    experts = _experts(True)
    experts.act_fn = module.Inkling2LoopSoftcappedSwiGLU(GATE_CAP, UP_CAP)
    assert (moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)) is routed
    if routed:
        x = _gate_up(torch.float32)
        assert _bits_equal(experts._apply_gate(x), sw.moe_swiglu_reference(x, sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP))


@own_classes
def test_gate_probe_runs_a_compiled_cache_act_fn_eagerly(tmp_path):
    # The cache wraps act_fn pieces in torch.compile: the probe must compare their eager body, without compiling.
    module = _cache_module(
        tmp_path, "unsloth_compiled_module_inkling2_loop_test_compiled",
        softcap_decorator = "@torch_compile_with_fallback(fullgraph = True, dynamic = True)",
    )
    experts = _experts(True)
    experts.act_fn = module.Inkling2LoopSoftcappedSwiGLU(GATE_CAP, UP_CAP)
    caps = moe_utils._inkling2_softcap_caps(experts)
    assert caps == (GATE_CAP, UP_CAP)
    torch._dynamo.reset()
    frames = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    moe_utils._INKLING2_PROBE.clear()
    try:
        assert moe_utils._inkling2_gate_probe(experts, _gate_up(torch.float32), caps)
    finally:
        moe_utils._INKLING2_PROBE.clear()
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == frames


def test_gate_probe_from_the_standalone_cache_copy(tmp_path):
    # unsloth_compiled_cache loads moe_utils.py as a top-level module, so relative imports there fail.
    import importlib.util
    import shutil
    import sys

    path = tmp_path / "moe_utils.py"
    shutil.copyfile(moe_utils.__file__, path)
    name = "unsloth_cached_moe_utils_inkling_probe_test"
    spec = importlib.util.spec_from_file_location(name, path)
    cached = importlib.util.module_from_spec(spec)
    sys.modules[name] = cached
    try:
        spec.loader.exec_module(cached)
        experts = _experts(True)
        assert cached._inkling2_gate_probe(experts, _gate_up(torch.float32), (GATE_CAP, UP_CAP))
    finally:
        sys.modules.pop(name, None)


def test_autodiff_transforms_keep_the_eager_activation():
    import torch.autograd.forward_ad as fwAD

    assert not moe_utils._autodiff_transform_active()
    seen = []

    def f(x):
        seen.append(moe_utils._autodiff_transform_active())
        return x.sum()

    torch.func.grad(f)(torch.ones(2))
    with fwAD.dual_level():
        seen.append(moe_utils._autodiff_transform_active())
    assert seen == [True, True]



def test_fx_tracing_and_compiled_frames_keep_the_eager_activation():
    from torch.fx.experimental.proxy_tensor import make_fx

    seen = []
    make_fx(lambda x: seen.append(sw.torch_mode_active()) or x * 2, tracing_mode = "real")(torch.ones(2))
    assert seen == [True] and not sw.torch_mode_active()


def test_in_place_class_patch_from_another_file_is_declined(monkeypatch):
    Activation = _layout()[0]
    experts = _experts(True)
    assert moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)
    original = Activation.forward

    def detached_gate(self, gate, *up):
        return original(self, gate.detach(), *up)

    monkeypatch.setattr(Activation, "forward", detached_gate)
    assert moe_utils._inkling2_softcap_caps(experts) is None


@own_classes
@pytest.mark.parametrize(
    "decorator", ["@torch_compiler_disable_unless_decode", "@torch_compile_with_fallback(fullgraph = True, dynamic = True)"],
)
def test_installed_cache_classes_accepted_and_replaced_helper_declined(tmp_path, monkeypatch, decorator):
    # unsloth_compile_transformers installs the cache classes into the transformers module, so they are "stock".
    from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

    tag = "a" if decorator.startswith("@torch_compiler") else "b"
    module = _cache_module(tmp_path, f"unsloth_compiled_module_inkling2_loop_installed_{tag}", softcap_decorator = decorator)
    experts = _experts(True)
    for name in ("Inkling2LoopSoftcap", "Inkling2LoopSoftcappedSwiGLU"):
        monkeypatch.setattr(modeling, name, getattr(module, name))
    experts.act_fn = module.Inkling2LoopSoftcappedSwiGLU(GATE_CAP, UP_CAP)
    assert moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)

    original = module.Inkling2LoopSoftcappedSwiGLU_forward

    def detached_gate(self, gate, up):
        return original(self, gate = gate.detach(), up = up)

    monkeypatch.setattr(module, "Inkling2LoopSoftcappedSwiGLU_forward", detached_gate)
    assert moe_utils._inkling2_softcap_caps(experts) is None


def test_batched_grads_take_the_reference_backward():
    seen = []

    def f(x):
        seen.append(sw._functorch_active())
        return x.sum()

    torch.func.grad(f)(torch.ones(2))
    assert seen == [True] and not sw._functorch_active()

    class Probe(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, grad):
            seen.append(sw._functorch_active(grad))
            return grad * 2

    x = torch.ones(2, requires_grad = True)
    torch.autograd.grad(Probe.apply(x), x, torch.ones(3, 2), is_grads_batched = True)
    assert seen[-1] is True


def test_grad_mode_decorated_override_is_declined(monkeypatch):
    Softcap = _layout()[1]
    experts = _experts(True)
    assert moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)
    monkeypatch.setattr(Softcap, "forward", torch.no_grad()(Softcap.forward))
    assert moe_utils._inkling2_softcap_caps(experts) is None


@cuda
def test_is_grads_batched_keeps_fusion_enabled():
    patch_inkling2_moe_experts()
    experts = _experts(True).cuda()
    x = _gate_up(torch.float16, device = "cuda").requires_grad_()
    calls = list(sw.FUSED_SWIGLU_CALLS)
    y = moe_utils._apply_own_gate(experts, x)
    assert sw.FUSED_SWIGLU_CALLS[0] == calls[0] + 1
    grads = torch.randn(3, *y.shape, device = "cuda", dtype = y.dtype)
    (g,) = torch.autograd.grad(y, x, grads, is_grads_batched = True)
    (ge,) = torch.autograd.grad(_eager_own_gate(experts, x), x, grads, is_grads_batched = True)
    assert _bits_equal(g, ge)
    assert not sw._STATE["failed"]


@own_classes
def test_grad_mode_wrapped_cache_delegate_is_declined(tmp_path, monkeypatch):
    module = _cache_module(tmp_path, "unsloth_compiled_module_inkling2_loop_test_nograd")
    experts = _experts(True)
    experts.act_fn = module.Inkling2LoopSoftcappedSwiGLU(GATE_CAP, UP_CAP)
    assert moe_utils._inkling2_softcap_caps(experts) == (GATE_CAP, UP_CAP)
    monkeypatch.setattr(module, "Inkling2LoopSoftcap_forward", torch.no_grad()(module.Inkling2LoopSoftcap_forward))
    assert moe_utils._inkling2_softcap_caps(experts) is None


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason = "torch 2.16 removed torch.jit.trace")
def test_jit_tracing_keeps_the_eager_activation(monkeypatch):
    patch_inkling2_moe_experts()
    experts = _experts(True)
    monkeypatch.setattr(moe_utils, "_inkling2_softcap_caps", lambda m: pytest.fail("fused path entered while tracing"))
    monkeypatch.setattr(moe_utils._MOE_FUSED_SWIGLU, "fused_swiglu_supported", lambda g: True)
    x = _gate_up(torch.float32)
    traced = torch.jit.trace(lambda t: moe_utils._apply_own_gate(experts, t), (x,), check_trace = False)
    assert _bits_equal(traced(x), _eager_own_gate(experts, x))


def test_selective_checkpoint_keeps_the_eager_activation(monkeypatch):
    # The cold probes mutate a tensor an aten.mul save policy would cache, failing the recompute.
    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

    patch_inkling2_moe_experts()
    experts = _experts(True)
    monkeypatch.setattr(moe_utils._MOE_FUSED_SWIGLU, "fused_swiglu_supported", lambda g: True)
    monkeypatch.setattr(moe_utils._MOE_FUSED_SWIGLU, "fused_swiglu_self_check", lambda *a: False)
    moe_utils._INKLING2_PROBE.clear()
    x = torch.randn(3, 96, requires_grad = True)

    def context():
        return create_selective_checkpoint_contexts([torch.ops.aten.mul.Tensor])

    y = checkpoint(lambda t: moe_utils._apply_own_gate(experts, t), x, use_reentrant = False, context_fn = context)
    (g,) = torch.autograd.grad(y.sum(), x)
    (ge,) = torch.autograd.grad(_eager_own_gate(experts, x).sum(), x)
    assert _bits_equal(g, ge)


def test_backward_traced_by_make_fx_uses_the_reference(monkeypatch):
    # Forward ran eagerly; make_fx tracing only the backward must not record the raw kernel's empty output.
    from torch.fx.experimental.proxy_tensor import make_fx

    monkeypatch.setattr(sw, "_fwd_impl", lambda gu, *cfg: sw.moe_swiglu_reference(gu, *cfg).contiguous())
    monkeypatch.setattr(sw, "_bwd_impl", lambda grad, gu, *cfg: torch.full_like(gu, 123.0))
    x = _gate_up(torch.float32, rows = 4).requires_grad_()
    y = sw._FusedSwiGLU.apply(x, sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP, True)
    grad = torch.randn(y.shape)
    want = sw.moe_swiglu_backward_reference(grad, x.detach(), sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP)
    for pre_dispatch in (False, True):
        gm = make_fx(lambda g: torch.autograd.grad(y, x, g, retain_graph = True)[0], pre_dispatch = pre_dispatch)(grad)
        assert _bits_equal(gm(grad), want)


def test_interleaved_backward_reference_zero_sign_matches_eager():
    x = torch.tensor([[0.25, 0.25]], dtype = torch.float16, requires_grad = True)
    grad = torch.tensor([[-(2.0 ** -24)]], dtype = torch.float16)
    gate, up = x[..., ::2].float(), x[..., 1::2].float()
    y = (torch.tanh(gate / GATE_CAP) * GATE_CAP * torch.sigmoid(gate) * (torch.tanh(up / UP_CAP) * UP_CAP)).half()
    (ge,) = torch.autograd.grad(y, x, grad)
    got = sw.moe_swiglu_backward_reference(grad, x.detach(), sw.ACT_INKLING_SOFTCAP, True, GATE_CAP, UP_CAP)
    assert _bits_equal(got, ge)


@cuda
def test_lazily_negated_grad_keeps_its_sign():
    patch_inkling2_moe_experts()
    experts = _experts(True).cuda()
    x = _gate_up(torch.float16, device = "cuda").requires_grad_()
    grad = torch._neg_view(torch.randn(x.shape[0], x.shape[1] // 2, device = "cuda").half())
    assert grad.is_neg()
    calls = sw.FUSED_SWIGLU_CALLS[1]
    (g,) = torch.autograd.grad(moe_utils._apply_own_gate(experts, x), x, grad)
    assert sw.FUSED_SWIGLU_CALLS[1] == calls + 1
    (ge,) = torch.autograd.grad(_eager_own_gate(experts, x), x, grad.resolve_neg())
    assert _bits_equal(g, ge)


@cuda
def test_lazily_negated_gate_up_keeps_its_sign():
    x = torch._neg_view(_gate_up(torch.float16, device = "cuda"))
    assert x.is_neg() and sw.fused_swiglu_supported(x)
    grad = torch.randn(x.shape[0], x.shape[1] // 2, device = "cuda").half()
    cfg = (sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, UP_CAP, True)
    xr = x.resolve_neg()
    assert _bits_equal(sw._launch_fwd(x, *cfg), sw._launch_fwd(xr, *cfg))
    assert _bits_equal(sw._launch_bwd(grad, x, *cfg), sw._launch_bwd(grad, xr, *cfg))


def test_fx_symbolic_trace_keeps_the_eager_activation():
    patch_inkling2_moe_experts()
    experts = _experts(True)

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = experts

        def forward(self, t):
            return moe_utils._apply_own_gate(self.experts, t)

    tracer = torch.fx.Tracer()
    tracer.is_leaf_module = lambda m, name: False
    gm = torch.fx.GraphModule(Gate(), tracer.trace(Gate()))
    x = _gate_up(torch.float32)
    assert _bits_equal(gm(x), _eager_own_gate(experts, x))


def _routed_experts(monkeypatch):
    # CPU stand-in for the launch: a marker output shows whether the fused route was taken.
    patch_inkling2_moe_experts()
    experts = _experts(True)
    monkeypatch.setattr(sw, "fused_swiglu_supported", lambda g: True)
    monkeypatch.setattr(sw, "fused_swiglu_self_check", lambda *a: True)
    monkeypatch.setattr(sw, "moe_fused_swiglu", lambda gu, *a: torch.full((*gu.shape[:-1], gu.shape[-1] // 2), 7.0))
    x = torch.ones(3, 96)
    assert (moe_utils._apply_own_gate(experts, x) == 7).all()  # warmed and routed
    return experts, x


def test_torch_function_mode_keeps_the_eager_activation(monkeypatch):
    from torch.overrides import TorchFunctionMode

    class DoubleSigmoid(TorchFunctionMode):
        def __torch_function__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            return out * 2 if func is torch.sigmoid else out

    experts, x = _routed_experts(monkeypatch)
    with DoubleSigmoid():
        got = moe_utils._apply_own_gate(experts, x)
        want = _eager_own_gate(experts, x)
    assert _bits_equal(got, want)


def test_module_compile_keeps_the_eager_activation(monkeypatch):
    experts, x = _routed_experts(monkeypatch)
    experts.act_fn.compile(backend = lambda gm, inputs: gm)
    assert not (moe_utils._apply_own_gate(experts, x) == 7).all()


def test_unhashable_callable_override_is_declined(monkeypatch):
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

    class Gate:
        __hash__ = None

        def __call__(self, gate_up):
            return gate_up[..., : gate_up.shape[-1] // 2]

    experts, x = _routed_experts(monkeypatch)
    monkeypatch.setattr(Inkling2LoopExperts, "_apply_gate", Gate())
    assert moe_utils._inkling2_softcap_caps(experts) is None


def test_non_reentrant_checkpoint_with_backward_only_mode(monkeypatch):
    from torch.utils.checkpoint import checkpoint
    from torch.utils.flop_counter import FlopCounterMode

    experts, _ = _routed_experts(monkeypatch)
    monkeypatch.setattr(sw, "moe_fused_swiglu", lambda gu, *a: gu[..., : gu.shape[-1] // 2] * 1.0)
    x = torch.randn(37, 96, requires_grad = True)
    y = checkpoint(lambda t: moe_utils._apply_own_gate(experts, t), x, use_reentrant = False)
    with FlopCounterMode(display = False):
        (g,) = torch.autograd.grad(y.sum(), x)
    (ge,) = torch.autograd.grad(_eager_own_gate(experts, x).sum(), x)
    assert _bits_equal(g, ge)


@cuda
@pytest.mark.parametrize("up_cap", [UP_CAP, 24.9, 1.1])
def test_reciprocal_of_a_non_fp32_cap_matches_eager(up_cap):
    cfg = (sw.ACT_INKLING_SOFTCAP, False, GATE_CAP, up_cap, True)
    x = torch.tensor([[64.0, 2.0 ** -30]], device = "cuda")
    x = torch.cat([x, _gate_up(torch.float32, rows = 8, inter = 4, device = "cuda")[:, [0, 4]]])
    grad = torch.ones(x.shape[0], 1, device = "cuda")
    assert _bits_equal(sw._launch_fwd(x, *cfg), sw.moe_swiglu_reference(x, *cfg))
    assert _bits_equal(sw._launch_bwd(grad, x, *cfg), sw.moe_swiglu_backward_reference(grad, x, *cfg))
