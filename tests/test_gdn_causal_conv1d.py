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

"""Triton GatedDeltaNet causal conv vs the transformers torch fallback."""

import copy
import inspect
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc  # noqa: E402
from _torch_version_tag import drop_rocm_tag  # noqa: E402

_HAS_CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not _HAS_CUDA, reason = "needs a CUDA or ROCm GPU")


def _inputs(B, D, T, W, dtype, bias, channel_last, seed = 0):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    if channel_last:
        x = torch.randn(B, T, D, device = "cuda", generator = g).to(dtype).transpose(1, 2)
    else:
        x = torch.randn(B, D, T, device = "cuda", generator = g).to(dtype)
    w = (torch.randn(D, W, device = "cuda", generator = g) * 0.5).to(dtype)
    b = (torch.randn(D, device = "cuda", generator = g) * 0.1).to(dtype) if bias else None
    dy = torch.randn(B, D, T, device = "cuda", generator = g).to(dtype)
    return x, w, b, dy


def _run(fn, x, w, b, dy, act):
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    b = b.detach().clone().requires_grad_(True) if b is not None else None
    y = fn(x, w, b, act)
    y.backward(dy)
    return y.detach(), x.grad, w.grad, (b.grad if b is not None else None)


def _oracle(x, w, b, dy, act):
    to64 = lambda t: t.double() if t is not None else None
    return _run(gcc.causal_conv1d_reference, to64(x), to64(w), to64(b), to64(dy), act)


def _rel(a, ref):
    a, ref = a.double(), ref.double()
    return ((a - ref).norm() / ref.norm().clamp_min(1e-30)).item()


SHAPES = [
    (1, 64, 1, 4), (2, 64, 3, 4), (1, 100, 63, 4), (2, 130, 65, 4),
    (2, 96, 1000, 3), (1, 70, 129, 2), (2, 6144, 4096, 4), (1, 6144, 1031, 4),
]


@requires_cuda
@pytest.mark.parametrize("B,D,T,W", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("act", ["silu", None])
@pytest.mark.parametrize("channel_last", [True, False])
def test_matches_reference(B, D, T, W, dtype, bias, act, channel_last):
    if D * T > 1 << 22 and (bias or act is None or not channel_last or dtype == torch.float16):
        pytest.skip("large shape: one config is enough")
    x, w, b, dy = _inputs(B, D, T, W, dtype, bias, channel_last)
    ours = _run(gcc.triton_causal_conv1d, x, w, b, dy, act)
    torch_ = _run(gcc.causal_conv1d_reference, x, w, b, dy, act)
    oracle = _oracle(x, w, b, dy, act)
    assert ours[0].shape == torch_[0].shape and ours[0].dtype == torch_[0].dtype
    assert ours[0].transpose(1, 2).is_contiguous()
    names = ("y", "dx", "dw", "db")
    for name, o, t, r in zip(names, ours, torch_, oracle):
        if r is None:
            assert o is None and t is None
            continue
        e_ours, e_torch = _rel(o, r), _rel(t, r)
        if dtype == torch.float32:
            assert e_ours < 1e-5, (name, e_ours, e_torch)
        else:
            # At most 2x torch's own rounding error, plus a small floor.
            floor = 4e-3 if dtype == torch.bfloat16 else 5e-4
            assert e_ours <= 2 * e_torch + floor, (name, e_ours, e_torch)
            assert _rel(o, t.to(o.dtype)) < 2 * floor + 2 * e_torch, (name, _rel(o, t), e_torch)


def _native_reference(x, w, b, act):
    """causal-conv1d's arithmetic: fp32 accumulate, bias and SiLU on the fp32 accumulator, one cast.
    Shifted multiply-adds, not F.conv1d, so cuDNN TF32 cannot change the fp32 sums."""
    T, W = x.shape[-1], w.shape[-1]
    xp = torch.nn.functional.pad(x.float(), (W - 1, 0))
    acc = sum(xp[:, :, j:j + T] * w.float()[:, j, None] for j in range(W))
    if b is not None:
        acc = acc + b.float()[:, None]
    if act is not None:
        acc = acc * torch.sigmoid(acc)
    return acc.to(x.dtype)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bitwise_forward_no_bias(dtype):
    x, w, _, _ = _inputs(2, 6144, 512, 4, dtype, False, True)
    y = gcc.triton_causal_conv1d(x, w, None, "silu")
    ref = _native_reference(x, w, None, "silu")
    frac_equal = (y == ref).float().mean().item()
    assert frac_equal > 0.95, frac_equal


@requires_cuda
def test_large_fp16_preactivation_stays_finite():
    # fp16 x and weights, fp32 pre-activation -80000 < -65504: causal-conv1d returns -0.
    B, T, D, W = 1, 64, 128, 4
    x = torch.full((B, D, T), -40000.0, device = "cuda", dtype = torch.float16)
    w = torch.zeros(D, W, device = "cuda", dtype = torch.float16)
    w[:, -1] = 2.0
    xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    y = gcc.triton_causal_conv1d(xr, wr, None, "silu")
    y.float().clamp(-1, 1).sum().backward()
    for t in (y, xr.grad, wr.grad):
        assert torch.isfinite(t).all()
    assert torch.equal(y, _native_reference(x, w, None, "silu"))


@requires_cuda
def test_frozen_weight_only_dx():
    x, w, _, dy = _inputs(2, 256, 300, 4, torch.bfloat16, False, True)
    xr = x.detach().clone().requires_grad_(True)
    y = gcc.triton_causal_conv1d(xr, w, None, "silu")
    y.backward(dy)
    assert xr.grad is not None and w.grad is None


@requires_cuda
def test_dispatch_fallbacks_and_kill_switch(monkeypatch):
    monkeypatch.delenv(gcc._KILL_SWITCH, raising = False)
    x, w, _, _ = _inputs(1, 64, 33, 4, torch.bfloat16, False, True)
    calls = []

    def torch_fn(hidden_states, weight, bias = None, activation = None, **kwargs):
        calls.append(1)
        return gcc.causal_conv1d_reference(hidden_states, weight, bias, activation)

    torch_fn.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"
    fn = gcc._make_hub_dispatch(torch_fn)
    before = dict(gcc.GDN_CAUSAL_CONV1D_STATS)
    fn(x, w, None, "silu")
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_fwd"] == before["triton_fwd"] + 1 and not calls
    fn(x.float().cpu(), w.float().cpu(), None, "silu")
    fn(x, w.float(), None, "silu")
    fn(x, w, None, "gelu")
    assert len(calls) == 3
    monkeypatch.setenv(gcc._KILL_SWITCH, "1")
    fn(x, w, None, "silu")
    assert len(calls) == 4
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_fwd"] == before["triton_fwd"] + 1


@requires_cuda
def test_legacy_entry_point(monkeypatch):
    monkeypatch.delenv(gcc._KILL_SWITCH, raising = False)
    x, w, b, _ = _inputs(2, 64, 40, 4, torch.bfloat16, True, True)
    before = gcc.GDN_CAUSAL_CONV1D_STATS["triton_fwd"]
    y = gcc._legacy_causal_conv1d_fn(x = x, weight = w, bias = b, activation = "silu", seq_idx = None)
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_fwd"] == before + 1
    assert _rel(y, gcc.causal_conv1d_reference(x, w, b, "silu")) < 1e-2


def test_oom_propagates_without_disabling(monkeypatch):
    monkeypatch.delenv(gcc._KILL_SWITCH, raising = False)
    monkeypatch.setattr(gcc, "_broken", False)
    monkeypatch.setattr(gcc, "_eligible", lambda *a: True)
    x = torch.zeros(1, 4, 3)

    def oom(*a):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(gcc, "triton_causal_conv1d", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        gcc._try_fast(x, x[0], None, "silu")
    assert gcc._broken is False

    def fail(*a):
        raise RuntimeError("triton launch failed")

    monkeypatch.setattr(gcc, "triton_causal_conv1d", fail)
    assert gcc._try_fast(x, x[0], None, "silu") is None
    assert gcc._broken is True


def test_legacy_keeps_configured_activation_cpu():
    import torch.nn.functional as F
    torch.manual_seed(0)
    x, w = torch.randn(2, 8, 11), torch.randn(8, 4)
    expected = F.gelu(F.conv1d(x, w.unsqueeze(1), None, padding = 3, groups = 8)[:, :, :11])
    torch.testing.assert_close(gcc._legacy_causal_conv1d_fn(x = x, weight = w, activation = "gelu"), expected)
    seq_idx = torch.zeros(2, 11, dtype = torch.int32)
    torch.testing.assert_close(
        gcc._legacy_causal_conv1d_fn(x = x, weight = w, activation = "gelu", seq_idx = seq_idx), expected,
    )


def test_legacy_seq_idx_cpu():
    import inspect
    # Named and honoured: unsloth's hybrid packing gate keys on a named `seq_idx`.
    assert "seq_idx" in inspect.signature(gcc._legacy_causal_conv1d_fn).parameters
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 8, 10, generator = g, dtype = torch.float64)
    w = torch.randn(8, 4, generator = g, dtype = torch.float64)
    b = torch.randn(8, generator = g, dtype = torch.float64)
    seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2, 2]], dtype = torch.int32)
    y = gcc._legacy_causal_conv1d_fn(x = x, weight = w, bias = b, activation = "silu", seq_idx = seq_idx)
    ref = torch.cat([
        gcc.causal_conv1d_reference(x[:, :, s:e], w, b, "silu") for s, e in ((0, 3), (3, 7), (7, 10))
    ], dim = -1)
    torch.testing.assert_close(y, ref)
    y = gcc._legacy_causal_conv1d_fn(x = x, weight = w, bias = b, activation = "silu", seq_idx = torch.zeros(1, 10, dtype = torch.int32))
    torch.testing.assert_close(y, gcc.causal_conv1d_reference(x, w, b, "silu"))
    with pytest.raises(NotImplementedError):
        gcc._legacy_causal_conv1d_fn(x = x, weight = w, initial_states = torch.zeros(1))


def _gdn_fn(module_name):
    def causal_conv1d_fn(hidden_states, weight, bias = None, activation = None, **kwargs):
        return gcc.causal_conv1d_reference(hidden_states, weight, bias, activation)

    causal_conv1d_fn.__module__ = module_name
    return causal_conv1d_fn


@pytest.fixture
def hub_kernels(monkeypatch):
    hub_kernels = pytest.importorskip("transformers.integrations.hub_kernels")
    if not hasattr(hub_kernels, "use_kernel_func_from_hub_with_fallback"):
        pytest.skip("transformers without use_kernel_func_from_hub_with_fallback")
    import transformers.integrations as integrations
    # On a CUDA host importing unsloth_zoo already patched it: start unpatched.
    original = _unpatched_decorator(hub_kernels.use_kernel_func_from_hub_with_fallback)
    monkeypatch.setattr(hub_kernels, "use_kernel_func_from_hub_with_fallback", original)
    monkeypatch.setattr(integrations, "use_kernel_func_from_hub_with_fallback", original)
    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: False)
    monkeypatch.delenv(gcc._KILL_SWITCH, raising = False)
    return hub_kernels


def _unpatched_decorator(decorator):
    return decorator.__wrapped__ if getattr(decorator, gcc._HUB_MARK, False) else decorator


@pytest.fixture(autouse = True)
def _restore_modeling_modules(monkeypatch):
    """The patch rebinds every imported target modeling module, not just the one a test asks for; restoring all keeps later tests starting from the same state."""
    import sys
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith("transformers.models.") or ".modeling_" not in module_name:
            continue
        names = vars(module)
        for attr in ("causal_conv1d_fn", "causal_conv1d_update", "use_kernel_func_from_hub_with_fallback"):
            if attr in names:
                monkeypatch.setattr(module, attr, names[attr])


def _real_gdn_modeling(monkeypatch, name = "transformers.models.qwen3_5.modeling_qwen3_5"):
    modeling = pytest.importorskip(name)
    if getattr(modeling, "causal_conv1d_fn", None) is None or not hasattr(modeling, "use_kernel_func_from_hub_with_fallback"):
        pytest.skip(f"transformers < 5.15 {name}")
    decorator = _unpatched_decorator(modeling.use_kernel_func_from_hub_with_fallback)
    # Both attributes are rebound: the patch also rebinds the decode update, and a test that leaves it patched changes what the next test starts from.
    for attr in ("causal_conv1d_fn", "causal_conv1d_update"):
        fn = getattr(modeling, attr, None)
        if fn is None:
            continue
        if gcc._is_marked(fn):
            # Rebuild from the first unpatched layer: functools.wraps copies the mark, so a patched one stays marked.
            base = fn
            while gcc._is_marked(base) and getattr(base, "__wrapped__", None) is not None:
                base = base.__wrapped__
            fn = decorator(attr, "causal_conv1d")(base)
        monkeypatch.setattr(modeling, attr, fn)
    monkeypatch.setattr(modeling, "use_kernel_func_from_hub_with_fallback", decorator)
    return modeling


def test_hub_decorator_wraps_only_gdn_fallbacks(hub_kernels):
    patched = gcc._patch_hub_decorator()
    assert getattr(patched, gcc._HUB_MARK, False)
    assert gcc._patch_hub_decorator() is patched
    gdn_fn = _gdn_fn("transformers.models.qwen3_5.modeling_qwen3_5")
    assert gcc._is_marked(patched("causal_conv1d_fn", "causal_conv1d")(gdn_fn))
    # Mamba2 mixers share both dispatches; models outside both lists keep the hub wrapper.
    for name in ("transformers.models.mamba2.modeling_mamba2", "transformers.models.nemotron_h.modeling_nemotron_h"):
        assert gcc._is_marked(patched("causal_conv1d_fn", "causal_conv1d")(_gdn_fn(name)))
        assert gcc._is_marked(patched("causal_conv1d_update", "causal_conv1d")(_gdn_fn(name)))
    assert gcc._is_marked(patched("causal_conv1d_update", "causal_conv1d")(gdn_fn))
    lfm2 = _gdn_fn("transformers.models.lfm2.modeling_lfm2")
    assert not gcc._is_marked(patched("causal_conv1d_fn", "causal_conv1d")(lfm2))
    assert not gcc._is_marked(patched("causal_conv1d_update", "causal_conv1d")(lfm2))

    import types
    legacy = types.ModuleType("legacy")
    legacy.causal_conv1d_fn = None
    assert gcc._rebind_module(legacy, patched)
    assert legacy.causal_conv1d_fn is gcc._legacy_causal_conv1d_fn


@pytest.mark.parametrize("hip", [None, "7.0"])
def test_patch_rebinds_the_real_modeling_module(hub_kernels, monkeypatch, hip):
    pytest.importorskip("triton")
    modeling = _real_gdn_modeling(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", hip)
    if not hip:
        drop_rocm_tag(monkeypatch, torch)
    assert not gcc._is_marked(modeling.causal_conv1d_fn)

    monkeypatch.setenv(gcc._KILL_SWITCH, "1")
    gcc.patch_gdn_causal_conv1d()
    monkeypatch.delenv(gcc._KILL_SWITCH)
    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: True)
    gcc.patch_gdn_causal_conv1d()
    assert not gcc._is_marked(modeling.causal_conv1d_fn)
    assert not getattr(hub_kernels.use_kernel_func_from_hub_with_fallback, gcc._HUB_MARK, False)

    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: False)
    gcc.patch_gdn_causal_conv1d()
    assert gcc._is_marked(modeling.causal_conv1d_fn)
    assert getattr(modeling.use_kernel_func_from_hub_with_fallback, gcc._HUB_MARK, False)
    x, w = torch.randn(1, 8, 5), torch.randn(8, 4)
    before = gcc.GDN_CAUSAL_CONV1D_STATS["fallback"]
    torch.testing.assert_close(modeling.causal_conv1d_fn(x, w, None, activation = "silu"), gcc.causal_conv1d_reference(x, w, None, "silu"))
    assert gcc.GDN_CAUSAL_CONV1D_STATS["fallback"] == before + 1


def test_real_package_must_be_usable(monkeypatch):
    import sys
    import types
    import importlib.util
    fake = types.ModuleType("causal_conv1d")
    fake.causal_conv1d_fn = None
    monkeypatch.setitem(sys.modules, "causal_conv1d", fake)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: object())
    assert not gcc._real_causal_conv1d_available()
    fake.causal_conv1d_fn = lambda *a, **k: None
    assert gcc._real_causal_conv1d_available()


@requires_cuda
def test_gated_delta_net_layer_engages_triton(hub_kernels, monkeypatch):
    modeling = _real_gdn_modeling(monkeypatch)
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    config = Qwen3_5TextConfig(
        hidden_size = 64, linear_num_value_heads = 2, linear_num_key_heads = 2,
        linear_key_head_dim = 16, linear_value_head_dim = 16, num_hidden_layers = 1,
        layer_types = ["linear_attention"],
    )
    torch.manual_seed(0)
    layer32 = modeling.Qwen3_5GatedDeltaNet(config, 0).cuda()
    layer = copy.deepcopy(layer32).to(torch.bfloat16)
    x = torch.randn(2, 33, 64, device = "cuda")

    def run(layer = layer, x = x.bfloat16()):
        layer.zero_grad(set_to_none = True)
        xr = x.clone().requires_grad_(True)
        y = layer(xr)
        y.float().square().sum().backward()
        return y.detach(), xr.grad, layer.conv1d.weight.grad

    oracle = run(layer32, x)
    ref = run()
    stats = dict(gcc.GDN_CAUSAL_CONV1D_STATS)
    gcc.patch_gdn_causal_conv1d()
    ours = run()
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_fwd"] == stats["triton_fwd"] + 1
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_bwd"] == stats["triton_bwd"] + 1
    # Against fp32, not the bf16 torch path: SiLU on the fp32 accumulator differs from it by design.
    for o, r, t in zip(ours, oracle, ref):
        assert _rel(o, r) <= 2 * _rel(t, r) + 4e-3, (_rel(o, r), _rel(t, r))
    monkeypatch.setenv(gcc._KILL_SWITCH, "1")
    run()
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_fwd"] == stats["triton_fwd"] + 1


@requires_cuda
def test_mamba2_mixer_engages_triton(hub_kernels, monkeypatch):
    modeling = _real_gdn_modeling(monkeypatch, "transformers.models.mamba2.modeling_mamba2")
    from transformers import Mamba2Config
    config = Mamba2Config(
        hidden_size = 64, num_heads = 4, head_dim = 32, expand = 2, n_groups = 1, state_size = 16,
        num_hidden_layers = 1, chunk_size = 16,
    )
    torch.manual_seed(0)
    layer = modeling.Mamba2Mixer(config, 0).cuda().to(torch.bfloat16)
    x = torch.randn(2, 33, 64, device = "cuda", dtype = torch.bfloat16)

    def run():
        layer.zero_grad(set_to_none = True)
        xr = x.clone().requires_grad_(True)
        y = layer(xr)
        y.float().square().sum().backward()
        return y.detach(), xr.grad, layer.conv1d.weight.grad

    ref = run()
    stats = dict(gcc.GDN_CAUSAL_CONV1D_STATS)
    gcc.patch_gdn_causal_conv1d()
    ours = run()
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_fwd"] == stats["triton_fwd"] + 1
    assert gcc.GDN_CAUSAL_CONV1D_STATS["triton_bwd"] == stats["triton_bwd"] + 1
    for o, r in zip(ours, ref):
        assert _rel(o, r) < 2e-2


def test_legacy_modeling_imported_at_patch_time(monkeypatch):
    # transformers < 5.15: the patch imports modeling modules itself.
    import importlib
    import sys
    import types
    monkeypatch.setattr(gcc, "_patch_hub_decorator", lambda: None)
    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, torch)
    monkeypatch.delenv(gcc._KILL_SWITCH, raising = False)
    pytest.importorskip("triton")
    imported = []
    for name in [f"transformers.models.{p}.modeling_{p}" for p in gcc._GDN_MODELING]:
        monkeypatch.delitem(sys.modules, name, raising = False)

    def fake_import(name):
        module = types.ModuleType(name)
        module.causal_conv1d_fn = None
        sys.modules[name] = module
        imported.append(name)
        return module

    monkeypatch.setattr(importlib, "import_module", fake_import)
    try:
        gcc.patch_gdn_causal_conv1d()
        assert len(imported) == len(gcc._GDN_MODELING)
        assert all(sys.modules[name].causal_conv1d_fn is gcc._legacy_causal_conv1d_fn for name in imported)
    finally:
        for name in imported:
            sys.modules.pop(name, None)


def test_fallback_counter_is_not_read_while_tracing(monkeypatch):
    # A global read inside a compiled region would become a guard and recompile every call.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x, w = torch.randn(1, 8, 5), torch.randn(8, 4)
    before = dict(gcc.GDN_CAUSAL_CONV1D_STATS)
    gcc._legacy_causal_conv1d_fn(x, w, None, activation = "silu")
    gcc._make_hub_dispatch(gcc.causal_conv1d_reference)(x, w, None, "silu")
    assert gcc.GDN_CAUSAL_CONV1D_STATS == before


@requires_cuda
@pytest.mark.parametrize("seq", [False, True])
def test_mamba_fused_conv_functions_match_reference(seq):
    B, T, D, W = 2, 70, 96, 4
    g = torch.Generator(device = "cuda").manual_seed(0)
    # mamba passes a (b, d, s) view of a channel-last slice of zxbcdt.
    big = torch.randn(B, T, D + 10, device = "cuda", generator = g).to(torch.bfloat16)
    x = big[:, :, 5:5 + D].transpose(1, 2)
    w = (torch.randn(D, W, device = "cuda", generator = g) * 0.5).to(torch.bfloat16)
    b = (torch.randn(D, device = "cuda", generator = g) * 0.1).to(torch.bfloat16)
    dout = torch.randn(B, T, D, device = "cuda", generator = g).to(torch.bfloat16).transpose(1, 2)
    seq_idx = None
    if seq:
        seq_idx = torch.zeros(B, T, dtype = torch.int32, device = "cuda")
        seq_idx[:, 30:] = 1
        seq_idx[1, 55:] = 2
    y = gcc.mamba_causal_conv1d_fwd_function(x, w, b, seq_idx, None, None, True)
    dx_buf = torch.empty_like(x)
    dx, dw, db, dinit = gcc.mamba_causal_conv1d_bwd_function(x, w, b, dout, seq_idx, None, None, dx_buf, False, True)
    assert dinit is None and dx is dx_buf

    xr, wr, br = (t.detach().double().requires_grad_(True) for t in (x, w, b))
    ref = gcc._causal_conv1d_reference_seq_idx(xr, wr, br, "silu", seq_idx)
    ref.backward(dout.double())
    assert _rel(y, ref.detach()) < 2e-2
    assert _rel(dx, xr.grad) < 2e-2
    assert _rel(dw, wr.grad) < 2e-2
    assert _rel(db, br.grad) < 2e-2
    with pytest.raises(NotImplementedError):
        gcc.mamba_causal_conv1d_fwd_function(x, w, b, None, torch.zeros(B, D, W - 1, device = "cuda"), None, True)


def test_install_mamba_ssm_triton_conv_only_fills_missing_functions(monkeypatch):
    import importlib
    import importlib.util
    import sys
    import types
    pytest.importorskip("triton")
    fake = types.ModuleType("mamba_ssm.ops.triton.ssd_combined")
    fake.causal_conv1d_fwd_function = None
    fake.causal_conv1d_bwd_function = None
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops.triton.ssd_combined", fake)
    real_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name, *a: fake if name == fake.__name__ else real_import(name, *a))
    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: object() if name == "mamba_ssm" else real_find(name, *a, **k))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, torch)
    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: False)
    monkeypatch.delenv(gcc._KILL_SWITCH, raising = False)

    assert gcc.install_mamba_ssm_triton_conv()
    assert fake.causal_conv1d_fwd_function is gcc.mamba_causal_conv1d_fwd_function
    assert gcc.mamba_fused_uses_triton_conv()
    assert gcc.install_mamba_ssm_triton_conv()  # idempotent

    real = lambda *a: None
    fake.causal_conv1d_fwd_function = real
    fake.causal_conv1d_bwd_function = real
    assert not gcc.install_mamba_ssm_triton_conv()
    assert fake.causal_conv1d_fwd_function is real

    fake.causal_conv1d_fwd_function = fake.causal_conv1d_bwd_function = None
    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: True)
    assert not gcc.install_mamba_ssm_triton_conv()
    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: False)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert not gcc.install_mamba_ssm_triton_conv()


@requires_cuda
def test_conv_launches_reuse_a_cached_plan(monkeypatch):
    if not gcc._triton_launcher_verified():
        pytest.skip("cached launcher needs Triton 3.6+")
    monkeypatch.setattr(gcc, "_conv_plans", {})
    monkeypatch.setattr(gcc, "_conv_fast_ok", {})
    x, w, b, dy = _inputs(2, 96, 70, 4, torch.bfloat16, True, True)
    seq_idx = torch.zeros(2, 70, dtype = torch.int32, device = "cuda")
    seq_idx[:, 40:] = 1
    outs = []
    for _ in range(3):  # full launch (plan cached), self-checked cached launch, cached launch
        y = gcc._launch_fwd(x.transpose(1, 2), w, b, "silu", seq_idx)
        dx, dw, db = gcc._launch_bwd(x.transpose(1, 2), w, b, dy.transpose(1, 2), "silu", True, True, True, seq_idx)
        outs.append((y, dx, dw, db))
    assert gcc._conv_fast_ok == {"fwd": True, "bwd_g": True, "bwd_dxdw": True}
    assert len(gcc._conv_plans) == 3
    for later in outs[1:]:
        for a, r in zip(later, outs[0]):
            assert torch.equal(a, r)


@requires_cuda
def test_conv_launch_skips_the_cache_when_unsafe(monkeypatch):
    monkeypatch.setattr(gcc, "_conv_plans", {})
    monkeypatch.setattr(gcc, "_conv_fast_ok", {})
    x, w, b, _ = _inputs(2, 64, 33, 4, torch.float16, True, False)
    monkeypatch.setattr(gcc, "_triton_launcher_verified", lambda: False)
    gcc._launch_fwd(x.transpose(1, 2), w, b, "silu")
    assert gcc._conv_plans == {}
    monkeypatch.setattr(gcc, "_triton_launcher_verified", lambda: True)
    # 2-byte offset: Triton would have specialized the plan on 16-byte alignment.
    xu = torch.empty(x.numel() + 1, dtype = x.dtype, device = "cuda")[1:].view_as(x).copy_(x)
    gcc._launch_fwd(xu.transpose(1, 2), w, b, "silu")
    assert gcc._conv_plans == {}


@requires_cuda
def test_conv_plan_cache_stays_bounded_over_variable_lengths(monkeypatch):
    if not gcc._triton_launcher_verified():
        pytest.skip("cached launcher needs Triton 3.6+")
    monkeypatch.setattr(gcc, "_conv_plans", {})
    monkeypatch.setattr(gcc, "_conv_fast_ok", {})
    cap = getattr(gcc, "_CONV_PLANS_MAX", 256)
    sizes = []
    for T in range(8, 8 + cap + 64):
        x, w, b, _ = _inputs(1, 64, T, 4, torch.bfloat16, True, True, seed = T)
        y = gcc._launch_fwd(x.transpose(1, 2), w, b, "silu")
        ref = gcc._launch_fwd(x.transpose(1, 2), w, b, "silu")
        assert torch.equal(y, ref)
        sizes.append(len(gcc._conv_plans))
    assert max(sizes) <= cap
    x, w, b, _ = _inputs(1, 64, 8, 4, torch.bfloat16, True, True, seed = 8)
    y = gcc._launch_fwd(x.transpose(1, 2), w, b, "silu")
    assert torch.equal(y, gcc._launch_fwd(x.transpose(1, 2), w, b, "silu"))
    assert len(gcc._conv_plans) <= cap


def test_mamba_drop_ins_take_the_torch_path_when_autograd_tracks(monkeypatch):
    called = []
    monkeypatch.setattr(gcc, "_launch_fwd", lambda *a, **k: called.append(1))
    x = torch.randn(1, 8, 5, requires_grad = True)
    w = torch.randn(8, 4)
    y = gcc.mamba_causal_conv1d_fwd_function(x, w, None, None, None, None, True)
    assert not called and y.requires_grad
    torch.testing.assert_close(y, gcc.causal_conv1d_reference(x, w, None, "silu"))


def _oracle_seq(x, w, b, seq_idx, act = "silu"):
    """fp64 per-position oracle with causal_conv1d's packing rules: taps stay in their segment and seq_idx < 0 padding outputs 0."""
    x, w = x.double(), w.double()
    b = b.double() if b is not None else None
    B, D, T = x.shape
    W = w.shape[1]
    cols = []
    for t in range(T):
        acc = torch.zeros(B, D, dtype = torch.float64, device = x.device)
        for j in range(W):
            s = t - (W - 1) + j
            if s < 0:
                continue
            same = (seq_idx[:, s] == seq_idx[:, t]).double().unsqueeze(1)
            acc = acc + x[:, :, s] * w[:, j] * same
        if b is not None:
            acc = acc + b
        if act is not None:
            acc = torch.nn.functional.silu(acc)
        cols.append(acc * (seq_idx[:, t] >= 0).double().unsqueeze(1))
    return torch.stack(cols, -1)


@requires_cuda
@pytest.mark.parametrize("wdtype", [torch.float32, torch.bfloat16])
def test_mamba_drop_ins_keep_the_parameter_dtype(wdtype):
    # Autocast gives causal_conv1d bf16 x with fp32 parameter: no downcast, fp32 accumulate, output in x dtype, dW/db in parameter dtype (DISPATCH_WTYPE).
    B, T, D, W = 2, 70, 96, 4
    g = torch.Generator(device = "cuda").manual_seed(0)
    x = torch.randn(B, T, D, device = "cuda", generator = g).to(torch.bfloat16).transpose(1, 2)
    w = (torch.randn(D, W, device = "cuda", generator = g) * 0.5).to(wdtype)
    b = (torch.randn(D, device = "cuda", generator = g) * 0.1).to(wdtype)
    dout = torch.randn(B, T, D, device = "cuda", generator = g).to(torch.bfloat16).transpose(1, 2)
    before = dict(gcc.GDN_CAUSAL_CONV1D_STATS)
    y = gcc.mamba_causal_conv1d_fwd_function(x, w, b, None, None, None, True)
    dx, dw, db, _ = gcc.mamba_causal_conv1d_bwd_function(x, w, b, dout, None, None, None, None, False, True)
    assert gcc.GDN_CAUSAL_CONV1D_STATS["mamba_fused_fwd"] == before["mamba_fused_fwd"] + 1
    assert gcc.GDN_CAUSAL_CONV1D_STATS["mamba_fused_bwd"] == before["mamba_fused_bwd"] + 1
    assert y.dtype == dx.dtype == torch.bfloat16 and dw.dtype == db.dtype == wdtype
    xr, wr, br = (t.detach().double().requires_grad_(True) for t in (x, w, b))
    ref = gcc.causal_conv1d_reference(xr, wr, br, "silu")
    ref.backward(dout.double())
    assert _rel(y, ref.detach()) < 2e-2
    assert _rel(dx, xr.grad) < 2e-2
    assert _rel(dw, wr.grad) < 2e-2
    assert _rel(db, br.grad) < 2e-2


@requires_cuda
@pytest.mark.parametrize("act", ["silu", None])
def test_negative_seq_idx_is_padding(act):
    # causal_conv1d zeroes output at seq_idx < 0 and no padding tap reaches a real position; the gradient of that
    # constant 0 is exact 0, so padding adds nothing to dx, dW, db.
    B, T, D, W = 2, 40, 64, 4
    g = torch.Generator(device = "cuda").manual_seed(1)
    x = torch.randn(B, T, D, device = "cuda", generator = g).to(torch.bfloat16).transpose(1, 2)
    w = (torch.randn(D, W, device = "cuda", generator = g) * 0.5).to(torch.bfloat16)
    b = (torch.randn(D, device = "cuda", generator = g) * 0.1).to(torch.bfloat16)
    dout = torch.randn(B, T, D, device = "cuda", generator = g).to(torch.bfloat16).transpose(1, 2)
    seq_idx = torch.zeros(B, T, dtype = torch.int32, device = "cuda")
    seq_idx[0, :5] = -1          # left padding
    seq_idx[0, 20:] = 1
    seq_idx[1, 25:30] = -1       # padding between two segments
    seq_idx[1, 30:] = 2
    seq_idx[1, 36:] = -1         # right padding
    silu = act is not None
    y = gcc.mamba_causal_conv1d_fwd_function(x, w, b, seq_idx, None, None, silu)
    dx, dw, db, _ = gcc.mamba_causal_conv1d_bwd_function(x, w, b, dout, seq_idx, None, None, None, False, silu)
    pad = (seq_idx < 0).unsqueeze(1).expand_as(y)
    assert torch.count_nonzero(y[pad]) == 0

    xr, wr, br = (t.detach().double().requires_grad_(True) for t in (x, w, b))
    ref = _oracle_seq(xr, wr, br, seq_idx, act)
    ref.backward(dout.double())
    assert _rel(y, ref.detach()) < 2e-2
    assert _rel(dx, xr.grad) < 2e-2
    assert _rel(dw, wr.grad) < 2e-2
    assert _rel(db, br.grad) < 2e-2
    # The torch reference the drop-ins fall back to follows the same rule.
    xr2, wr2, br2 = (t.detach().double().requires_grad_(True) for t in (x, w, b))
    ref2 = gcc._causal_conv1d_reference_seq_idx(xr2, wr2, br2, act, seq_idx, pad_negative = True)
    ref2.backward(dout.double())
    torch.testing.assert_close(ref2, ref.detach())
    torch.testing.assert_close(wr2.grad, wr.grad)
    torch.testing.assert_close(xr2.grad, xr.grad)


@requires_cuda
def test_mamba_drop_ins_launch_with_the_fp32_parameter(monkeypatch):
    # No bf16 copy of an fp32 weight / bias: the kernels read the parameter itself.
    seen = []
    real_fwd, real_bwd = gcc._launch_fwd, gcc._launch_bwd
    monkeypatch.setattr(gcc, "_launch_fwd", lambda x, w, b, *a, **k: seen.append((w.dtype, b.dtype)) or real_fwd(x, w, b, *a, **k))
    monkeypatch.setattr(gcc, "_launch_bwd", lambda x, w, b, *a, **k: seen.append((w.dtype, b.dtype)) or real_bwd(x, w, b, *a, **k))
    x = torch.randn(1, 40, 64, device = "cuda").to(torch.bfloat16).transpose(1, 2)
    w, b = torch.randn(64, 4, device = "cuda"), torch.randn(64, device = "cuda")
    gcc.mamba_causal_conv1d_fwd_function(x, w, b, None, None, None, True)
    gcc.mamba_causal_conv1d_bwd_function(x, w, b, torch.randn_like(x), None, None, None, None, False, True)
    assert seen == [(torch.float32, torch.float32)] * 2


@requires_cuda
def test_cuda_graph_capture_after_one_warmup(monkeypatch):
    # The launcher's self-check syncs to the host and would invalidate CUDA graph capture; one eager warm-up builds plans so capture takes the full launch.
    if not gcc._triton_launcher_verified():
        pytest.skip("cached launcher needs Triton 3.6+")
    monkeypatch.setattr(gcc, "_conv_plans", {})
    monkeypatch.setattr(gcc, "_conv_fast_ok", {})
    x0, w0, b0, dy = _inputs(1, 64, 64, 4, torch.float32, True, False)
    x, w, b = (t.detach().clone().requires_grad_(True) for t in (x0, w0, b0))

    def step():
        y = gcc.triton_causal_conv1d(x, w, b, "silu")
        y.backward(dy)
        return y

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = step().detach().clone()
        eager_grads = [t.grad.clone() for t in (x, w, b)]
        for t in (x, w, b):
            t.grad = None
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    assert len(gcc._conv_plans) == 3 and gcc._conv_fast_ok == {}

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = step()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, eager)
    for t, ref in zip((x, w, b), eager_grads):
        assert torch.equal(t.grad, ref)
    # No verdict was recorded while capturing: the next eager call still runs the self-check.
    assert gcc._conv_fast_ok == {}
    for t in (x, w, b):
        t.grad = None
    assert torch.equal(step(), eager)
    assert gcc._conv_fast_ok == {"fwd": True, "bwd_g": True, "bwd_dxdw": True}


@requires_cuda
def test_wrong_cached_launch_still_caught_after_a_capture(monkeypatch):
    # Skipping the self-check during capture must not skip it for good: a wrong cached launch is still caught on the first eager cached launch.
    if not gcc._triton_launcher_verified():
        pytest.skip("cached launcher needs Triton 3.6+")
    monkeypatch.setattr(gcc, "_conv_plans", {})
    monkeypatch.setattr(gcc, "_conv_fast_ok", {})
    x, w, b, _ = _inputs(1, 64, 64, 4, torch.float32, True, False)
    ref = gcc._launch_fwd(x.transpose(1, 2), w, b, "silu")  # builds the plan
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = gcc._launch_fwd(x.transpose(1, 2), w, b, "silu")
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, ref) and gcc._conv_fast_ok == {}
    monkeypatch.setattr(gcc, "_conv_fast_launch", lambda plan, ptrs, ints, consts: ptrs[3].add_(1))
    assert torch.equal(gcc._launch_fwd(x.transpose(1, 2), w, b, "silu"), ref)
    assert gcc._conv_fast_ok == {"fwd": False}


@requires_cuda
@pytest.mark.parametrize("xdtype", [torch.float16, torch.bfloat16])
def test_mamba_mixed_dtype_preactivation_stays_in_the_parameter_dtype(xdtype):
    # fp16 x with fp32 parameter: SiLU must see the fp32 pre-activation, as narrowing -360000 to fp16 first gives -inf and SiLU then NaN; bf16 must agree too.
    B, T, D, W = 1, 8, 64, 4
    x = torch.full((B, T, D), -30000.0, device = "cuda", dtype = xdtype).transpose(1, 2)
    w = torch.full((D, W), 3.0, device = "cuda")
    g = torch.Generator(device = "cuda").manual_seed(0)
    dout = torch.randn(B, T, D, device = "cuda", generator = g).to(xdtype).transpose(1, 2)
    before = dict(gcc.GDN_CAUSAL_CONV1D_STATS)
    y = gcc.mamba_causal_conv1d_fwd_function(x, w, None, None, None, None, True)
    dx, dw, db, _ = gcc.mamba_causal_conv1d_bwd_function(x, w, None, dout, None, None, None, None, False, True)
    assert gcc.GDN_CAUSAL_CONV1D_STATS["mamba_fused_fwd"] == before["mamba_fused_fwd"] + 1
    assert gcc.GDN_CAUSAL_CONV1D_STATS["mamba_fused_bwd"] == before["mamba_fused_bwd"] + 1
    assert db is None
    xr, wr = (t.detach().clone().requires_grad_(True) for t in (x, w))
    ref = gcc.causal_conv1d_reference(xr, wr, None, "silu")
    ref.backward(dout)
    for ours, theirs in ((y, ref.detach()), (dx, xr.grad), (dw, wr.grad)):
        assert torch.isfinite(theirs).all()
        assert torch.isfinite(ours).all()
        assert torch.equal(ours, theirs)


_REVERSE_MIXED_SCRIPT = r"""
import json, sys, torch
from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc
gcc._conv_launch = lambda name, kernel, grid, ptrs, ints, consts, num_warps, outs: kernel[grid](
    *(ptrs + ints + consts), num_warps = num_warps,
)
out = {"file": gcc.__file__}
for xdtype in (torch.float32, torch.bfloat16):
    x = torch.full((1, 8, 64), -30000.0, dtype = xdtype)
    w = torch.full((64, 4), 3.0, dtype = torch.float16)
    y = gcc._launch_fwd(x, w, None, "silu")
    dx, dw, _ = gcc._launch_bwd(x, w, None, torch.ones_like(x), "silu", True, True, False)
    out[str(xdtype)] = [int(t.isnan().sum() + t.isinf().sum()) for t in (y, dx, dw)]
print("RESULT " + json.dumps(out))
"""


def test_reverse_mixed_dtype_preactivation_does_not_overflow():
    # fp16 weights with wider x: rounding the fp32 accumulator to fp16 before SiLU gives -inf, then NaN.
    pytest.importorskip("triton")
    import json
    import subprocess
    import sys
    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    proc = subprocess.run([sys.executable, "-c", _REVERSE_MIXED_SCRIPT], env = env, capture_output = True, text = True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))
    result = json.loads(line[len("RESULT "):])
    assert result.pop("file") == gcc.__file__
    assert result == {"torch.float32": [0, 0, 0], "torch.bfloat16": [0, 0, 0]}
    # The torch references the drop-ins fall back to follow the same rule.
    for xdtype in (torch.float32, torch.bfloat16):
        x = torch.full((1, 64, 8), -30000.0, dtype = xdtype)
        w = torch.full((64, 4), 3.0, dtype = torch.float16)
        seq_idx = torch.zeros(1, 8, dtype = torch.int64)
        assert torch.isfinite(gcc.causal_conv1d_reference(x, w, None, "silu")).all()
        ref = gcc._causal_conv1d_reference_seq_idx(x, w, None, "silu", seq_idx, pad_negative = True)
        assert torch.isfinite(ref).all()


_FP32_SILU_SCRIPT = r"""
import json, torch
from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc
gcc._conv_launch = lambda name, kernel, grid, ptrs, ints, consts, num_warps, outs: kernel[grid](
    *(ptrs + ints + consts), num_warps = num_warps,
)
out = {"file": gcc.__file__}
# fp16 x and weights: the fp32 pre-activation -80000 does not fit fp16, SiLU of it is -0.
x = torch.full((1, 32, 64), -40000.0, dtype = torch.float16)
w = torch.zeros(64, 4, dtype = torch.float16)
w[:, -1] = 2.0
y = gcc._launch_fwd(x, w, None, "silu")
dx, dw, _ = gcc._launch_bwd(x, w, None, torch.ones_like(x), "silu", True, True, False)
out["nonfinite"] = [int((~torch.isfinite(t)).sum()) for t in (y, dx, dw)]
# One live tap: the fp32 accumulator is exactly x * w, so SiLU on it then one cast is the whole
# rule. fp16 only: the interpreter's bf16 store does not round to nearest.
gen = torch.Generator().manual_seed(7301)
x = (torch.randn(2, 40, 64, generator = gen) * 4).half()
w = torch.zeros(64, 4, dtype = torch.float16)
w[:, -1] = torch.randn(64, generator = gen).half()
acc = x.float() * w[:, -1].float()
want = (acc / (1 + torch.exp(-acc))).half()
got = gcc._launch_fwd(x, w, None, "silu")
out["mismatch"] = int((got != want).sum()) / got.numel()
out["max_ulps"] = int((got.view(torch.int16).int() - want.view(torch.int16).int()).abs().max())
print("RESULT " + json.dumps(out))
"""


def test_silu_runs_on_the_fp32_accumulator():
    # causal-conv1d applies SiLU to the fp32 accumulator, then casts once. Rounding the accumulator
    # to fp16 first turns a finite input into -inf, then NaN, in the output and both gradients.
    pytest.importorskip("triton")
    import json
    import subprocess
    import sys
    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    proc = subprocess.run([sys.executable, "-c", _FP32_SILU_SCRIPT], env = env, capture_output = True, text = True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))
    result = json.loads(line[len("RESULT "):])
    assert result.pop("file") == gcc.__file__
    assert result["nonfinite"] == [0, 0, 0], result
    # fp32 sigmoid formulas may differ in the last bit; rounding the accumulator first misses ~25%.
    assert result["mismatch"] < 0.01 and result["max_ulps"] <= 1, result


def _kernels_func_layer(func):
    # kernels' use_kernel_forward_from_hub on a function: a Func() module whose class forward
    # closes over the decorated function and that keeps no __wrapped__ (kernels 0.16 / 0.17).
    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    return Func()


def test_patch_rebinds_a_hub_layer_imported_before_the_patch(hub_kernels, monkeypatch):
    # Modeling module imported with kernels installed before the patch: its conv is already a hub
    # layer. Packed calls must still reach the Triton dispatch, not the "install causal_conv1d" error.
    pytest.importorskip("triton")
    modeling = _real_gdn_modeling(monkeypatch)
    monkeypatch.setattr(hub_kernels, "use_kernel_forward_from_hub", lambda name: _kernels_func_layer)
    decorator = hub_kernels.use_kernel_func_from_hub_with_fallback
    for attr in ("causal_conv1d_fn", "causal_conv1d_update"):
        fn = getattr(modeling, attr)
        # Without kernels the module holds transformers' wrapper; decorate its torch function again as import would.
        if isinstance(fn, torch.nn.Module):
            # Skip because with kernels installed the module already holds the real layer (no __wrapped__ to rebuild from).
            pytest.skip("kernels installed: test_patch_rebinds_the_real_modeling_module covers the real layer")
        layer = decorator(attr, "causal_conv1d")(fn.__wrapped__)
        assert isinstance(layer, torch.nn.Module) and not hasattr(layer, "__wrapped__")
        monkeypatch.setattr(modeling, attr, layer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, torch)
    gcc.patch_gdn_causal_conv1d()
    assert gcc._is_marked(modeling.causal_conv1d_fn)
    assert gcc._is_marked(modeling.causal_conv1d_update)
    x, w = torch.randn(1, 8, 10), torch.randn(8, 4)
    seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2, 2]], dtype = torch.int32)
    y = modeling.causal_conv1d_fn(x, w, None, activation = "silu", seq_idx = seq_idx)
    expected = torch.cat([
        gcc.causal_conv1d_reference(x[..., a:b], w, None, "silu") for a, b in ((0, 3), (3, 7), (7, 10))
    ], dim = -1)
    torch.testing.assert_close(y, expected)


def test_qwen4_exp_gdn_conv_honours_seq_idx(hub_kernels, monkeypatch):
    # The torch fallback drops seq_idx, so the hybrid packing gate refuses padding-free rows.
    pytest.importorskip("triton")
    if torch.version.hip is not None:
        pytest.skip("the Triton seq_idx conv is CUDA only; ROCm keeps transformers' conv")
    modeling = _real_gdn_modeling(monkeypatch, "transformers.models.qwen4_exp.modeling_qwen4_exp")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, torch)
    gcc.patch_gdn_causal_conv1d()
    assert gcc._is_marked(modeling.causal_conv1d_fn)
    assert gcc._is_marked(modeling.causal_conv1d_update)
    g = torch.Generator().manual_seed(0)
    x, w, b = torch.randn(1, 8, 12, generator = g), torch.randn(8, 4, generator = g), torch.randn(8, generator = g)
    cuts = ((0, 1), (1, 6), (6, 12))   # a 1-token document, one wider than the kernel, the rest
    seq_idx = torch.cat([torch.full((e - s,), i, dtype = torch.int32) for i, (s, e) in enumerate(cuts)])[None]
    y = modeling.causal_conv1d_fn(x, w, b, activation = "silu", seq_idx = seq_idx)
    expected = torch.cat([gcc.causal_conv1d_reference(x[..., s:e], w, b, "silu") for s, e in cuts], dim = -1)
    torch.testing.assert_close(y, expected)


def _torch_function(fn):
    """The transformers function under the hub wrapper (a kernels layer has no __wrapped__)."""
    return inspect.unwrap(getattr(fn, "__wrapped__", None) or gcc._hub_layer_torch_function(fn))


@pytest.mark.parametrize("family", ["qwen4_exp", "qwen4_moe"])
def test_rebound_conv_keeps_the_dilation_transformers_passes(hub_kernels, monkeypatch, family):
    """transformers 5.26: the PLE layer calls causal_conv1d_fn(dilation = ngram_size). CPU inputs take the torch path, so this fails on the dropped keyword alone."""
    modeling = _real_gdn_modeling(monkeypatch, f"transformers.models.{family}.modeling_{family}")
    stock = _torch_function(modeling.causal_conv1d_fn)
    if "dilation" not in inspect.signature(stock).parameters:
        pytest.skip("transformers < 5.26: causal_conv1d_fn has no dilation")
    assert gcc._rebind_module(modeling, gcc._patch_hub_decorator())
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(2, 8, 40, generator = g), torch.randn(8, 4, generator = g)
    for dilation in (1, 3):
        got = modeling.causal_conv1d_fn(x, w, None, activation = "silu", dilation = dilation)
        torch.testing.assert_close(got, stock(x, w, None, "silu", dilation = dilation))


def _tiny_qwen4(family):
    from transformers import AutoConfig, AutoModelForCausalLM
    text = dict(
        model_type = f"{family}_text", vocab_size = 512, hidden_size = 64, num_hidden_layers = 4,
        layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32, linear_key_head_dim = 16, linear_value_head_dim = 16,
        linear_num_key_heads = 2, linear_num_value_heads = 4, num_experts = 4, num_experts_per_tok = 2,
        moe_intermediate_size = 32, shared_expert_intermediate_size = 32, hc_count = 4, hc_lowrank = 8, ple_layer_ids = [2],
        ple_embed_dim = 64, ngram_vocab_size_base = 100, make_ngram_vocab_size_divisible_by = 16, split_ngram_parts = 2,
        indexer_n_heads = 2, indexer_kv_heads = 1, indexer_head_dim = 16, indexer_budget = 8, indexer_compress_ratio = 4,
        eos_token_id = 1, output_gate_type = "sigmoid", max_position_embeddings = 512,
        rope_parameters = {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                           "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )
    config = AutoConfig.for_model(family, text_config = text, vision_config = {
        "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64,
    }).text_config
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            # Zero-initialised projections would hide what a layer adds.
            if parameter.dim() > 1 and not parameter.any():
                torch.nn.init.normal_(parameter, std = 0.02)
    return model


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks = requires_cuda)])
@pytest.mark.parametrize("family", ["qwen4_exp", "qwen4_moe"])
def test_tiny_qwen4_with_the_conv_patch_matches_transformers(hub_kernels, monkeypatch, family, device):
    """Whole model, every layer that calls causal_conv1d_fn: transformers' own function first, then Unsloth's in its place."""
    modeling = _real_gdn_modeling(monkeypatch, f"transformers.models.{family}.modeling_{family}")
    model = _tiny_qwen4(family).to(device)
    ids = torch.randint(2, 512, (2, 40), generator = torch.Generator().manual_seed(1)).to(device)
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    assert gcc._rebind_module(modeling, gcc._patch_hub_decorator())
    with torch.no_grad():
        got = model(input_ids = ids).logits
    torch.testing.assert_close(got, expected, rtol = 1e-4, atol = 1e-5)


def test_packed_conv_keeps_the_dilation(hub_kernels, monkeypatch):
    """Packed rows with a dilation: each sequence equals transformers' dilated conv on that sequence alone."""
    modeling = _real_gdn_modeling(monkeypatch, "transformers.models.qwen4_moe.modeling_qwen4_moe")
    stock = _torch_function(modeling.causal_conv1d_fn)
    if "dilation" not in inspect.signature(stock).parameters:
        pytest.skip("transformers < 5.26: causal_conv1d_fn has no dilation")
    dispatch = gcc._make_hub_dispatch(stock)
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(1, 8, 30, generator = g), torch.randn(8, 4, generator = g)
    bounds = ((0, 7), (7, 19), (19, 30))
    seq_idx = torch.cat([torch.full((e - s,), i) for i, (s, e) in enumerate(bounds)]).unsqueeze(0)
    got = dispatch(x, w, None, "silu", seq_idx = seq_idx, dilation = 3)
    want = torch.cat([stock(x[:, :, s:e], w, None, "silu", dilation = 3) for s, e in bounds], dim = -1)
    torch.testing.assert_close(got, want)
    with pytest.raises(NotImplementedError, match = "stride"):
        gcc._packed_torch_conv(x, w, None, "silu", seq_idx, {"stride": 2}, ["stride"])
