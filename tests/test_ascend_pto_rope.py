"""CPU tests for the optional one-token RoPE route. No Ascend import required."""
from functools import wraps
import sys
from types import FunctionType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from unsloth_zoo import device_type
from unsloth_zoo.temporary_patches import common
from unsloth_zoo.temporary_patches.ascend_pto_rope import patch_ascend_pto_rope


def rotate_half(x):
    left, right = x.chunk(2, dim = -1)
    return torch.cat((-right, left), dim = -1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids = None, unsqueeze_dim = 1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


@pytest.fixture
def configured(monkeypatch):
    # Isolate each target. The host's installed Transformers may have a newer
    # signature, and another test may have already imported a modeling module.
    modules = {}
    for family in ("qwen3", "qwen2", "llama"):
        name = f"transformers.models.{family}.modeling_{family}"
        module = ModuleType(name)
        module.torch = torch
        for fn in (rotate_half, apply_rotary_pos_emb):
            setattr(module, fn.__name__, FunctionType(fn.__code__, vars(module), fn.__name__, fn.__defaults__))
        monkeypatch.setitem(sys.modules, name, module)
        modules[family] = module
    monkeypatch.setenv("UNSLOTH_PTO_ROPE", "1")
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE", True)
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE_PARTIAL", False)
    monkeypatch.setattr(device_type, "DEVICE_TYPE", "npu")
    backend = Mock(side_effect = AssertionError("unexpected backend call"))
    monkeypatch.setitem(sys.modules, "unsloth_pto_rope", SimpleNamespace(try_rope = backend))
    return modules, backend


def test_registered_once_on_each_supported_module(configured):
    modules, _ = configured
    assert patch_ascend_pto_rope in common.TEMPORARY_PATCHES
    original = [m.apply_rotary_pos_emb for m in modules.values()]
    patch_ascend_pto_rope(phase = "pre_compile")
    assert original == [m.apply_rotary_pos_emb for m in modules.values()]
    patch_ascend_pto_rope()
    installed = [m.apply_rotary_pos_emb for m in modules.values()]
    assert [fn.__wrapped__ for fn in installed] == original
    patch_ascend_pto_rope()
    assert installed == [m.apply_rotary_pos_emb for m in modules.values()]


@pytest.mark.parametrize("flag", ["0", "", "true", None])
def test_requires_opt_in(configured, monkeypatch, flag):
    modules, _ = configured
    if flag is None:
        monkeypatch.delenv("UNSLOTH_PTO_ROPE")
    else:
        monkeypatch.setenv("UNSLOTH_PTO_ROPE", flag)
    before = modules["qwen3"].apply_rotary_pos_emb
    patch_ascend_pto_rope()
    assert modules["qwen3"].apply_rotary_pos_emb is before


@pytest.mark.parametrize("device", ["cuda", "xpu", "cpu", "mlx"])
def test_non_npu_unchanged(configured, monkeypatch, device):
    modules, _ = configured
    before = modules["qwen3"].apply_rotary_pos_emb
    monkeypatch.setattr(device_type, "DEVICE_TYPE", device)
    patch_ascend_pto_rope()
    assert modules["qwen3"].apply_rotary_pos_emb is before


@pytest.mark.parametrize("reason", ["missing", "env", "compiled", "partial", "override", "signature"])
def test_unsupported_configuration(configured, monkeypatch, reason):
    modules, _ = configured
    module = modules["qwen3"]
    if reason == "missing":
        monkeypatch.setitem(sys.modules, "unsloth_pto_rope", None)
    elif reason == "env":
        monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE")
    elif reason == "compiled":
        monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE", False)
    elif reason == "partial":
        monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE_PARTIAL", True)
    elif reason == "override":
        @wraps(module.apply_rotary_pos_emb)
        def replacement(*args, **kwargs):
            raise AssertionError("must preserve caller's function")
        module.apply_rotary_pos_emb = replacement
    elif reason == "signature":
        module.apply_rotary_pos_emb = module.rotate_half
    before = module.apply_rotary_pos_emb
    patch_ascend_pto_rope()
    assert module.apply_rotary_pos_emb is before


def test_cpu_forward_and_backward(configured):
    modules, backend = configured
    module = modules["qwen3"]
    q = torch.randn(2, 4, 1, 64, requires_grad = True)
    k = torch.randn(2, 2, 1, 64, requires_grad = True)
    angles = torch.randn(2, 1, 64)
    inputs = (q, k, angles.cos(), angles.sin())
    original = module.apply_rotary_pos_emb(*inputs)
    expected = torch.autograd.grad(sum(t.sum() for t in original), (q, k))
    patch_ascend_pto_rope()
    out = module.apply_rotary_pos_emb(*inputs)
    grads = torch.autograd.grad(sum(t.sum() for t in out), (q, k))
    for a, b in zip(original + expected, out + grads):
        assert torch.equal(a, b)
    with torch.inference_mode():
        module.apply_rotary_pos_emb(*inputs)
    backend.assert_not_called()


def test_simulated_npu_dispatch_and_fallback(configured, monkeypatch):
    modules, backend = configured
    module = modules["qwen3"]
    patch_ascend_pto_rope()
    q = torch.randn(1, 4, 1, 64, dtype = torch.bfloat16)
    k = q[:, :2]
    cos = sin = torch.ones(1, 1, 64, dtype = q.dtype)
    inputs = (q, k, cos, sin)
    expected = apply_rotary_pos_emb(*inputs)
    sentinel = (q.clone(), k.clone())
    # Only the device label is simulated. The fallback runs real CPU math.
    with monkeypatch.context() as context:
        context.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
        module.apply_rotary_pos_emb(*inputs)
        with torch.inference_mode():
            module.apply_rotary_pos_emb(q.expand(1, 4, 2, 64), k.expand(1, 2, 2, 64), cos, sin)
            module.apply_rotary_pos_emb(q.float(), k, cos, sin)
            module.apply_rotary_pos_emb(*inputs, position_ids = torch.zeros(1))
            module.apply_rotary_pos_emb(*inputs, unsqueeze_dim = 2)
            backend.assert_not_called()
            backend.side_effect = [sentinel, None]
            assert module.apply_rotary_pos_emb(*inputs) is sentinel
            fallback = module.apply_rotary_pos_emb(*inputs)
    assert backend.call_count == 2
    assert all(torch.equal(x, y) for x, y in zip(expected, fallback))


def test_does_not_bypass_later_rotate_half_override(configured, monkeypatch):
    modules, backend = configured
    module = modules["qwen3"]
    patch_ascend_pto_rope()
    q = torch.ones(1, 4, 1, 64, dtype = torch.bfloat16)
    k = torch.ones(1, 2, 1, 64, dtype = q.dtype)
    cos = sin = torch.ones(1, 1, 64, dtype = q.dtype)
    module.rotate_half = torch.zeros_like
    with torch.inference_mode(), monkeypatch.context() as context:
        context.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
        actual = module.apply_rotary_pos_emb(q, k, cos, sin)
    backend.assert_not_called()
    assert torch.equal(actual[0], q) and torch.equal(actual[1], k)


def test_skip_tracing_and_compiling(configured, monkeypatch):
    modules, backend = configured
    module = modules["llama"]
    patch_ascend_pto_rope()
    q = torch.randn(1, 4, 1, 64, dtype = torch.bfloat16)
    k = q[:, :2]
    cos = sin = torch.ones(1, 1, 64, dtype = q.dtype)
    expected = apply_rotary_pos_emb(q, k, cos, sin)
    for owner, name in ((torch.compiler, "is_compiling"), (torch.jit, "is_tracing")):
        with torch.inference_mode(), monkeypatch.context() as context:
            context.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
            context.setattr(owner, name, lambda: True)
            actual = module.apply_rotary_pos_emb(q, k, cos, sin)
        assert all(torch.equal(x, y) for x, y in zip(expected, actual))
    backend.assert_not_called()


def test_submission_error_propagates(configured, monkeypatch):
    modules, backend = configured
    module = modules["qwen2"]
    patch_ascend_pto_rope()
    q = torch.randn(1, 4, 1, 64, dtype = torch.bfloat16)
    cos = sin = torch.ones(1, 1, 64, dtype = q.dtype)
    backend.side_effect = RuntimeError("launch failed")
    with torch.inference_mode(), monkeypatch.context() as context:
        context.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
        with pytest.raises(RuntimeError, match = "launch failed"):
            module.apply_rotary_pos_emb(q, q, cos, sin)
    backend.assert_called_once()


def test_regenerated_attention_uses_its_own_globals(configured, monkeypatch):
    modules, backend = configured
    modeling = modules["qwen3"]
    generated = ModuleType("unsloth_compiled_module_qwen3")
    generated.torch = torch
    monkeypatch.setitem(sys.modules, generated.__name__, generated)

    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim = 1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin

    for fn in (rotate_half, apply_rotary_pos_emb):
        local = FunctionType(fn.__code__, vars(generated), fn.__name__, fn.__defaults__)
        setattr(generated, fn.__name__, local)
        setattr(modeling, fn.__name__, local)
    saved = generated.apply_rotary_pos_emb
    patch_ascend_pto_rope()
    fast = generated.apply_rotary_pos_emb
    assert fast is modeling.apply_rotary_pos_emb
    assert fast.__wrapped__ is saved
    patch_ascend_pto_rope()
    assert fast is generated.apply_rotary_pos_emb

    q = torch.randn(1, 4, 1, 64, dtype = torch.bfloat16)
    k = q[:, :2]
    cos = sin = torch.ones(1, 1, 64, dtype = q.dtype)
    sentinel = (q.clone(), k.clone())
    backend.side_effect = [sentinel, None]
    with torch.inference_mode(), monkeypatch.context() as context:
        context.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
        assert fast(q, k, cos, sin) is sentinel
        fallback = fast(q, k, cos, sin, 1)
        alternate = fast(q, k, cos, sin, 2)
    assert backend.call_count == 2
    for dim, actual in ((1, fallback), (2, alternate)):
        expected = saved(q, k, cos, sin, dim)
        assert all(torch.equal(x, y) for x, y in zip(expected, actual))


@pytest.mark.parametrize("regenerated", [False, True])
def test_kernel_module_keeps_per_layer_overrides(configured, monkeypatch, regenerated):
    kernels = pytest.importorskip("kernels", minversion = "0.19.1")
    from types import MethodType

    modules, backend = configured
    module = modules["qwen3"]
    raw = module.apply_rotary_pos_emb
    exported = kernels.use_kernel_forward_from_hub("rotary_pos_emb")(raw)
    module.apply_rotary_pos_emb = exported

    if regenerated:
        generated = ModuleType("unsloth_compiled_module_qwen3")
        generated.torch = torch
        generated.apply_rotary_pos_emb = exported
        generated.rotate_half = FunctionType(rotate_half.__code__, vars(generated))
        module.rotate_half = generated.rotate_half
        monkeypatch.setitem(sys.modules, generated.__name__, generated)

    @kernels.use_kernelized_func(exported)
    class Attention(torch.nn.Module):
        def forward(self, *args):
            return module.apply_rotary_pos_emb(*args)

    layer = Attention()
    other = Attention()
    calls = []
    local = other._kernel_funcs["rotary_pos_emb"]
    local.forward = MethodType(lambda self, *args: "custom", local)
    handle = exported.register_forward_pre_hook(lambda *args: calls.append(1))
    try:
        patch_ascend_pto_rope()
        first = type(exported).forward
        patch_ascend_pto_rope()
        assert type(exported).forward is first
        assert module.apply_rotary_pos_emb is exported
        q = torch.randn(1, 4, 1, 64, dtype = torch.bfloat16)
        cos = sin = torch.ones(1, 1, 64, dtype = q.dtype)
        args = (q, q[:, :2], cos, sin)
        sentinel = (q.clone(), q[:, :2].clone())
        backend.side_effect = [sentinel, None]
        with torch.inference_mode(), monkeypatch.context() as context:
            context.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
            assert other(*args) == "custom"
            assert layer(*args) is sentinel
            result = layer(*args)
        assert backend.call_count == 2 and len(calls) == 3
        assert all(torch.equal(x, y) for x, y in zip(result, raw(*args)))
        module.rotate_half = torch.zeros_like
        with torch.inference_mode(), monkeypatch.context() as context:
            context.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
            fallback = layer(*args)
        assert backend.call_count == 2
        assert all(torch.equal(x, y) for x, y in zip(fallback, args[:2]))
    finally:
        handle.remove()


@pytest.mark.parametrize("on_instance", [True, False])
def test_kernel_module_preserves_replaced_forward(configured, monkeypatch, on_instance):
    kernels = pytest.importorskip("kernels", minversion = "0.19.1")
    modules, backend = configured
    module = modules["qwen3"]
    raw = module.apply_rotary_pos_emb
    exported = kernels.use_kernel_forward_from_hub("rotary_pos_emb")(raw)
    module.apply_rotary_pos_emb = exported
    original = type(exported).forward

    @wraps(original)
    def override(*args, **kwargs):
        return "custom"

    owner = exported if on_instance else type(exported)
    monkeypatch.setattr(owner, "forward", override)
    before = type(exported).forward
    patch_ascend_pto_rope()
    assert type(exported).forward is before
    assert module.apply_rotary_pos_emb is exported
    assert exported() == "custom"
    backend.assert_not_called()
