# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A small LoRA keeps its effect on a bfloat16 base: the base product adds onto the LoRA term."""
import copy
import sys
import time
import types

import pytest
import torch
import torch._dynamo
from torch import nn

import unsloth_zoo  # noqa: F401
from unsloth_zoo.compiler import _patch_lora_first, patch_lora_forwards

peft = pytest.importorskip("peft")
from peft.tuners.lora.layer import Linear as LoraLinear

BF16 = torch.bfloat16
COMPILED_KEEPS_PEFTS_ORDER = tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10)
K, N, R = 256, 192, 8


@pytest.fixture(scope="module", autouse=True)
def patched(tmp_path_factory):
    before = LoraLinear.forward
    patch_lora_forwards({})
    assert "lora_first_forward" in LoraLinear.forward.__code__.co_names
    # Compiled tests retrace this forward; torch's default limit of 8 is too low, FastModel sets 1024.
    with torch._dynamo.config.patch(cache_size_limit=1024):
        yield
    LoraLinear.forward = before


def _layer(size=2e-4, bias=False, dropout=0.0, base_bias=False, dtype=BF16):
    torch.manual_seed(0)
    base = nn.Linear(K, N, bias=base_bias)
    config = peft.LoraConfig(r=R, lora_alpha=R, target_modules=["0"], lora_dropout=dropout, lora_bias=bias)
    layer = peft.get_peft_model(nn.Sequential(base), config, autocast_adapter_dtype=False).base_model.model[0]
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    with torch.no_grad():
        B.normal_()
        B.mul_(size * base.weight.norm() / (B @ A).norm())
        if bias:
            layer.lora_B["default"].bias.normal_(std=0.01)
    layer.to(dtype).train()
    return layer


def _x(rows=2048):
    return torch.randn(2, rows, K, generator=torch.Generator().manual_seed(1)).to(BF16)


def _grads(layer, x):
    x = x.clone().requires_grad_(True)
    y = layer(x)
    dy = torch.randn(y.shape, generator=torch.Generator().manual_seed(2)).to(y.dtype)
    params = [p for p in layer.parameters() if p.requires_grad]
    return [y.detach(), *torch.autograd.grad(y, [x, *params], dy)]


def _exact(layer, x):
    exact = copy.deepcopy(layer).float()
    return _grads(exact, x.float())


@pytest.fixture
def first(monkeypatch):
    calls = []
    globals_ = LoraLinear.forward.__globals__
    real = globals_["lora_first_forward"]

    def spy(*args):
        out = real(*args)
        calls.append(out is not None)
        return out

    monkeypatch.setitem(globals_, "lora_first_forward", spy)
    return calls


@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_a_small_lora_keeps_its_effect(first, bias, base_bias):
    layer, x = _layer(bias=bias, base_bias=base_bias), _x()
    got, want = _grads(layer, x), _exact(layer, x)
    assert first[0]
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    term = (x.float() @ A.float().t()) @ B.float().t()
    with torch.no_grad():
        saved = B.clone()
        B.zero_()
        off = layer(x)
        B.copy_(saved)
    kept = ((got[0].float() - off.float()) * term).sum() / term.square().sum()
    assert 0.9 < kept < 1.1
    for a, b in zip(got, want):
        assert (a.float() - b).norm() < 0.01 * b.norm()


def _autocast(on=True):
    return torch.autocast("cpu", BF16, enabled=on)


def test_a_small_lora_on_a_float32_base_keeps_its_effect_under_autocast(first):
    # FastModel with dtype=torch.float32: the trainer runs it under bfloat16 autocast.
    layer, x = _layer(dtype=torch.float32, base_bias=True), _x().float()
    want = _exact(layer, x)
    first.clear()
    with _autocast():
        got = _grads(layer, x)
    assert first == [True] and got[0].dtype == BF16
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    assert B.dtype == torch.float32
    term = (x @ A.t()) @ B.t()
    with torch.no_grad(), _autocast():
        saved = B.clone()
        B.zero_()
        off = layer(x)
        B.copy_(saved)
    kept = ((got[0].float() - off.float()) * term).sum() / term.square().sum()
    assert 0.9 < kept < 1.1
    for a, b in zip(got, want):
        assert (a.float() - b).norm() < 0.01 * b.norm()
    first.clear()
    layer(x)
    assert first == [False]


@pytest.fixture
def padded(monkeypatch):
    from unsloth_zoo import rocm_gemm_ktail as kt

    monkeypatch.setattr(kt, "KTAIL_FORCE", True)
    monkeypatch.setattr(kt, "KTAIL_OFF", False)
    monkeypatch.setitem(LoraLinear.forward.__globals__, "torch_lora_ktail_force", True)
    seen, real = [], kt.tokens_mm
    monkeypatch.setattr(kt, "tokens_mm", lambda a, b, alpha=1.0: seen.append(a.shape[1]) or real(a, b, alpha))
    return seen


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_a_small_lora_keeps_its_effect_with_padded_gradients(first, padded, monkeypatch, bias, base_bias, on):
    layer, x = _layer(bias=bias, base_bias=base_bias), _x(1039)
    monkeypatch.setitem(LoraLinear.forward.__globals__, "torch_lora_first", on)
    got, want = _grads(layer, x), _exact(layer, x)
    assert first[0] is on and padded[:2] == [2078, 2078]
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    term = (x.float() @ A.float().t()) @ B.float().t()
    with torch.no_grad():
        B.zero_()
        off = layer(x)
    kept = ((got[0].float() - off.float()) * term).sum() / term.square().sum()
    assert 0.9 < kept < 1.1 if on else kept < 0.5
    for a, b in zip(got, want):
        assert (a.float() - b).norm() < 0.01 * b.norm()


@pytest.mark.parametrize("input_dtype", [torch.float32, BF16])
def test_padded_gradients_are_those_of_the_other_order(first, padded, monkeypatch, input_dtype):
    layer, x = _layer(size=0.1), _x(39).to(input_dtype)
    layer.lora_A.float(), layer.lora_B.float()
    with torch.autocast("cpu", dtype=BF16):
        new = _grads(layer, x)
        monkeypatch.setitem(LoraLinear.forward.__globals__, "torch_lora_first", False)
        old = _grads(layer, x)
    assert first == [True, False] and padded == [78] * 4
    assert (new[1] - old[1]).norm() <= 0.004 * old[1].norm()
    for a, b in zip(new[2:], old[2:]):
        torch.testing.assert_close(a, b)


def test_every_layer_of_a_chain_takes_the_padded_path(first, padded):
    layers = nn.Sequential(*[_layer(size=0.1, bias=bias) for bias in (False, True, False)])
    back = [nn.Linear(N, K, bias=False, dtype=BF16) for _ in range(2)]
    _grads(nn.Sequential(layers[0], back[0], layers[1], back[1], layers[2]), _x(39))
    assert first == [True] * 3 and padded == [78] * 6


@pytest.mark.parametrize("bias", [False, True])
def test_an_input_without_a_token_axis_keeps_its_shape(padded, bias):
    layer, x = _layer(size=0.1, bias=bias), _x(1)[0, 0]
    got, want = _grads(layer, x), _exact(layer, x)
    assert got[0].shape == (N,) and padded[:2] == [1, 1]
    for a, b in zip(got, want):
        assert (a.float() - b).norm() < 0.01 * b.norm()


@pytest.mark.parametrize("bias", [False, True])
def test_a_compiled_step_gives_the_padded_gradients(monkeypatch, bias):
    if COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    from unsloth_zoo import rocm_gemm_ktail as kt

    layer, x = _layer(bias=bias), _x(39)
    plain = _grads(layer, x)
    monkeypatch.setattr(kt, "KTAIL_FORCE", True)
    monkeypatch.setattr(kt, "KTAIL_OFF", False)
    monkeypatch.setitem(LoraLinear.forward.__globals__, "torch_lora_ktail_force", True)
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    compiled.parameters = layer.parameters
    for a, b in zip(_grads(compiled, x), plain):
        assert (a.float() - b.float()).norm() <= 0.01 * b.float().norm()


def test_dropout_draws_the_same_mask(first, monkeypatch):
    layer, x = _layer(size=0.1, dropout=0.5), _x()
    torch.manual_seed(3)
    new = _grads(layer, x)
    monkeypatch.setitem(LoraLinear.forward.__globals__, "torch_lora_first", False)
    torch.manual_seed(3)
    old = _grads(layer, x)
    assert first == [True, False]
    for a, b in zip(new, old):
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()


def _hooked(layer):
    layer.base_layer.register_forward_hook(lambda module, args, output: output)


def _two_adapters(layer):
    layer.update_layer("second", R, lora_alpha=R, config=peft.LoraConfig(r=R)) if "config" in (
        LoraLinear.update_layer.__code__.co_varnames
    ) else layer.update_layer("second", R, R, 0.0, True, False)
    layer.to(BF16)
    layer.set_adapter(["default", "second"])


def _trained_base(layer):
    layer.base_layer.weight.requires_grad_(True)


def _own_forward(layer):
    layer.base_layer.forward = layer.base_layer.forward


def _placed(layer, **changes):
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    hook = AlignDevicesHook(execution_device="cpu", **changes)
    add_hook_to_module(layer.base_layer, hook)
    return hook


def _placed_and_hooked(layer):
    _placed(layer)
    _hooked(layer)


def _replaced_before_the_split(layer):
    own = layer.base_layer.forward
    layer.base_layer.forward = lambda x: own(x)
    _placed(layer)


def _replaced_after_the_split(layer):
    _placed(layer)
    moved = layer.base_layer.forward
    layer.base_layer.forward = lambda x: moved(x)


@pytest.mark.parametrize("change", [
    _hooked, _trained_base, _own_forward, _placed_and_hooked, _replaced_before_the_split, _replaced_after_the_split,
])
def test_what_keeps_pefts_order(first, change):
    layer, x = _layer(size=0.1), _x(8)
    change(layer)
    layer(x)
    assert first == [False]


def test_a_model_split_over_cards_keeps_a_small_lora(first):
    layer, x = _layer(), _x()
    want = _grads(layer, x)
    _placed(layer)
    assert all(torch.equal(a, b) for a, b in zip(_grads(layer, x), want))
    assert first == [True, True]


def _packed(layer):
    base = layer.base_layer
    base._unsloth_lora_add = lambda rows: lambda delta: torch.addmm(delta, rows, base.weight.t())


def _unsloths(base, forward, slot="forward"):
    forward.__module__ = "unsloth.kernels.int8_lora"
    setattr(base, slot, types.MethodType(forward, base))


def test_a_packed_layer_of_a_split_model_keeps_a_small_lora(first):
    grads, x = [], _x()
    for packed in (False, True):
        torch.manual_seed(5)
        layer = _layer()
        _placed(layer)
        if packed:
            _packed(layer)
        grads.append(_grads(layer, x))
    assert first == [True, True]
    assert all(torch.equal(a, b) for a, b in zip(*grads))


@pytest.mark.parametrize("slot", ["forward", "_old_forward"])
@pytest.mark.parametrize("compiled", [False, True])
def test_an_int8_or_fp8_base_of_a_split_model_keeps_a_small_lora(first, slot, compiled):
    if compiled and COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    layer, x = _layer(), _x()
    want = _grads(layer, x)
    _placed(layer)
    _packed(layer)
    # int8 bases replace accelerate's forward, torchao's FP8 bases the one inside it.
    _unsloths(layer.base_layer, lambda self, x: pytest.fail("rounded before the LoRA"), slot)
    run = layer
    if compiled:
        run = torch.compile(layer, backend="aot_eager")
        run.parameters = layer.parameters
    assert all(torch.equal(a, b) for a, b in zip(_grads(run, x), want))
    assert False not in first


def _bound_after_the_split(layer):
    _placed(layer)
    moved = layer.base_layer.forward
    layer.base_layer.forward = types.MethodType(lambda self, x: moved(x), layer.base_layer)


@pytest.mark.parametrize("change", [_replaced_before_the_split, _replaced_after_the_split, _bound_after_the_split])
def test_another_tools_forward_on_an_int8_or_fp8_base_of_a_split_model_still_runs(first, change):
    layer = _layer()
    _packed(layer)
    _unsloths(layer.base_layer, lambda self, x: nn.functional.linear(x, self.weight))
    change(layer)
    layer(_x())
    assert first == [False]


def test_an_int8_base_split_after_it_was_made_keeps_a_small_lora(first):
    layer = _layer()
    _packed(layer)
    _unsloths(layer.base_layer, lambda self, x: pytest.fail("rounded before the LoRA"))
    _placed(layer)
    layer(_x())
    assert first == [True]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("adapters", [1, 2])
def test_every_packed_layer_of_a_split_chain_takes_the_fast_path(first, adapters, compiled):
    if compiled and COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    layers = [_layer(size=0.1) for _ in range(3)]
    fail = lambda self, x: pytest.fail("rounded before the LoRA")
    for layer, kind in zip(layers, ("forward", "_old_forward", "4-bit")):
        base = layer.base_layer
        if adapters == 2:
            _two_adapters(layer)
        _packed(layer)
        if kind == "4-bit":  # the method is on the class
            add = staticmethod(base.__dict__.pop("_unsloth_lora_add"))
            base.__class__ = type("Packed", (nn.Linear,), {"_unsloth_lora_add": add, "forward": fail})
        _placed(layer)
        if kind != "4-bit":
            _unsloths(base, fail, kind)
    back = [nn.Linear(N, K, bias=False, dtype=BF16) for _ in range(2)]
    chain = nn.Sequential(layers[0], back[0], layers[1], back[1], layers[2])
    run = chain
    if compiled:
        run = torch.compile(chain, backend="aot_eager", fullgraph=True)
        run.parameters = chain.parameters
    _grads(run, _x())
    assert compiled or first == [True] * 3


@pytest.mark.parametrize("change", [None, _placed, _two_adapters])
def test_few_rows_through_a_packed_layer_of_a_split_model_keep_pefts_order(first, change):
    layer = _layer()
    _packed(layer)
    if change is not None:
        change(layer)
    layer(_x(383))  # two rows of tokens: 766
    layer(_x(384))
    assert first == [change is None, True]
    torch.compile(layer, backend="aot_eager")(_x(383))
    assert first[-1] is not COMPILED_KEEPS_PEFTS_ORDER


@pytest.mark.parametrize("packed", [False, True])
def test_a_layer_with_one_of_two_active_adapters(first, packed):
    layer, x = _layer(), _x()
    if packed:
        _packed(layer)
    layer.set_adapter(["default", "on_other_layers"])
    layer(x)
    assert first == [True]


def test_every_layer_of_a_chain_takes_the_fast_path(first):
    split, two, plain = [_layer(size=0.1) for _ in range(3)]
    _placed(split)
    _two_adapters(two)
    back = [nn.Linear(N, K, bias=False, dtype=BF16) for _ in range(2)]
    _grads(nn.Sequential(split, back[0], two, back[1], plain), _x(39))
    assert first == [True] * 3


@pytest.mark.parametrize("change", [dict(offload=True), dict(no_grad=True)])
def test_a_hook_that_does_more_than_move_the_input_still_runs(first, change):
    layer, x = _layer(), _x()
    hook = _placed(layer, **{k: v for k, v in change.items() if k == "offload"})
    hook.no_grad = change.get("no_grad", False)
    assert layer(x).shape == (*x.shape[:-1], N) and first == [False]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("packed, scales, bias", [(False, (1, 1), False), (True, (1, 1), False), (True, (1.7, 0.6), True)])
def test_two_adapters_are_rounded_once(first, packed, scales, bias, compiled):
    if compiled and COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    layer, x = _layer(base_bias=bias, bias=bias), _x()
    _two_adapters(layer)
    layer.scaling.update(zip(("default", "second"), scales))
    with torch.no_grad():
        layer.lora_B["second"].weight.copy_(layer.lora_B["default"].weight.roll(1, 0))
    want = _exact(layer, x)
    with torch.no_grad():
        off = copy.deepcopy(layer)
        for B in off.lora_B.values():
            B.weight.zero_()
        off = off(x).float()
    first.clear()
    if packed:
        _packed(layer)
    run = layer
    if compiled:
        run = torch.compile(layer, backend="aot_eager")
        run.parameters = layer.parameters
    got = _grads(run, x)
    for a, b in zip(got, want):
        assert (a.float() - b).norm() < 0.01 * b.norm()
    A, B = layer.lora_A, layer.lora_B
    term = sum(layer.scaling[k] * (x.float() @ A[k].weight.float().t()) @ B[k].weight.float().t() for k in B)
    assert False not in first and 0.9 < ((got[0].float() - off) * term).sum() / term.square().sum() < 1.1


def test_one_token_without_core_and_float32_keep_pefts_order(first, monkeypatch):
    monkeypatch.delitem(sys.modules, "unsloth.kernels.utils", raising=False)
    layer = _layer().eval()
    with torch.no_grad():
        layer(_x(1))
        layer(_x(4))
        layer.float()(_x(4).float())
    assert first == [False, True, False]


@pytest.fixture
def core(monkeypatch):
    """What the decode of unsloth.kernels.utils offers."""
    casts = []

    def fast_lora_weights(A, B, dtype):
        casts.append(dtype)
        return A.to(dtype), B.to(dtype)

    utils = types.SimpleNamespace(
        LORA_FUSED_PASSES=True, _DECODE_LORA_FIRST=True, _fast_lora_weights=fast_lora_weights,
        _add_product=lambda update, a, b, scale: update(a, b, beta=scale), casts=casts,
    )
    monkeypatch.setitem(sys.modules, "unsloth.kernels.utils", utils)
    return utils


@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize("rows", [2, 8])
@pytest.mark.parametrize("compiled", [False, True])
def test_one_token_of_a_reply_adds_the_lora_as_the_prompt_does(first, core, compiled, rows, base_bias):
    if compiled and COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    layer, x = _layer(base_bias=base_bias).eval(), _x(rows // 2).view(rows, 1, K)
    step = torch.compile(layer, backend="eager", fullgraph=True) if compiled else layer
    with torch.inference_mode():
        prompt = layer(x.view(1, rows, K)).view(rows, 1, N)
        got = step(x)
        assert compiled or (first == [True, True] and core.casts == [BF16])
        core._DECODE_LORA_FIRST = False
        old = step(x)
        core._DECODE_LORA_FIRST, core.LORA_FUSED_PASSES = True, False
        assert torch.equal(step(x), old)  # vLLM's order for GRPO with vLLM
    assert torch.equal(got, prompt)
    assert not torch.equal(old, prompt)


@pytest.mark.parametrize("rows", [1, 2, 8])
def test_one_token_with_two_adapters_needs_no_launch_more_than_pefts_order(first, core, rows):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Launches(TorchDispatchMode):
        names = ("mm", "addmm", "addmm_", "add", "add_", "mul", "mul_", "fill_", "zero_", "new_zeros", "zeros")

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.overloadpacket.__name__
            self.seen += [name] if name in self.names else []
            return func(*args, **(kwargs or {}))

    layer, x = _layer().eval(), _x(rows).reshape(-1, 1, K)[:rows]
    _two_adapters(layer)
    layer.scaling["second"] = 0.5
    with torch.no_grad():
        layer.lora_B["second"].weight.copy_(layer.lora_B["default"].weight.roll(1, 0))
        prompt = layer(x.view(1, rows, K)).view(rows, 1, N) if rows > 1 else None
        with Launches() as step:
            step.seen = []
            got = layer(x)
        seen = step.seen
        core._DECODE_LORA_FIRST = False
        with Launches() as step:
            step.seen = []
            layer(x)
    assert len(seen) == 5 == len(step.seen), (seen, step.seen)
    assert prompt is None or torch.equal(got, prompt)


@pytest.mark.parametrize("bias, base_bias", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("scales", [(1.7, 0.6), (0.0, 0.6), (1.7, 0.6, 0.3), (1.7, 0.0, 0.3), (0.0, 0.0, 0.0)])
def test_one_token_through_a_chain_with_several_adapters_writes_into_no_weight(first, core, scales, bias, base_bias):
    layers = [_layer(size=0.1, bias=bias, base_bias=base_bias).eval() for _ in range(3)]
    for layer in layers:
        _two_adapters(layer)
        names = ["default", "second", "third"][:len(scales)]
        for name in names[1:]:
            layer.lora_A[name] = copy.deepcopy(layer.lora_A["default"])
            layer.lora_B[name] = copy.deepcopy(layer.lora_B["default"])
            layer.lora_dropout[name] = nn.Identity()
            layer.lora_B[name].weight.data = layer.lora_B[name].weight.data.roll(len(name), 0)
        layer.scaling.update(zip(names, scales))
        layer.set_adapter(names)
    back = [nn.Linear(N, K, bias=False, dtype=BF16) for _ in range(2)]
    chain, x = nn.Sequential(layers[0], back[0], layers[1], back[1], layers[2]), _x(2).view(4, 1, K)
    # The cached weights of `core` are the weights themselves here.
    kept = [x, *chain.parameters()]
    before = [t.detach().clone() for t in kept]
    with torch.no_grad():
        got = chain(x)
        assert first == [True] * 3
        want = copy.deepcopy(chain).float()(x.float())
    assert all(torch.equal(a, b) for a, b in zip(kept, before))
    assert (got.float() - want).norm() < 0.02 * want.norm()


def test_grpo_with_vllm_rounds_like_vllm(first, monkeypatch):
    utils = types.SimpleNamespace(LORA_FUSED_PASSES=False)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.utils", utils)
    layer = _layer()
    layer(_x(8))
    utils.LORA_FUSED_PASSES = True
    layer(_x(8))
    assert first == [False, True]


def test_a_base_with_its_own_product(first):
    """4-bit and int8 bases: Unsloth sets _unsloth_lora_add beside its own forward."""
    layer, x = _layer(), _x(16)
    base = layer.base_layer
    weight = base.weight
    base.forward = lambda x: x @ weight.t()
    base._unsloth_lora_add = lambda x: lambda delta: torch.addmm(delta, x, weight.t())
    want = _grads(_layer(), x)
    for a, b in zip(_grads(layer, x), want):
        assert torch.equal(a, b)
    base._unsloth_lora_add = lambda x: None
    layer(x)
    assert first == [True, True, False]


class Linear4bit(nn.Linear):
    """As bitsandbytes' layer after Unsloth's patch: named by its class, the method on the class."""
    seen = []

    def _unsloth_lora_add(self, rows):
        self.seen.append(rows.dtype)

        def add(delta):
            with torch.autocast("cpu", enabled=False):
                return torch.addmm(delta.to(rows.dtype), rows, self.weight.to(rows.dtype).t())

        return add


@pytest.mark.parametrize("compute", [torch.float32, BF16])
@pytest.mark.parametrize("input_dtype", [torch.float32, BF16])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_4bit_layer_loaded_in_float32_gets_its_input_unrounded(compiled, input_dtype, compute):
    if compiled and COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    layer, x = _layer(size=1e-3, dtype=torch.float32), (_x(32).float() * 1.0001).to(input_dtype)
    base = layer.base_layer
    base.__class__, base.compute_dtype, Linear4bit.seen = Linear4bit, compute, []
    keeps = compiled and compute is input_dtype is torch.float32
    run = layer
    if compiled:
        run = torch.compile(layer, backend="aot_eager", fullgraph=True)
        run.parameters = layer.parameters
    want = _exact(layer, x)[0]
    with _autocast():
        got = _grads(run, x)
    assert Linear4bit.seen and set(Linear4bit.seen) == {torch.float32 if keeps else BF16}
    assert got[0].dtype is (torch.float32 if keeps else BF16) and got[1].dtype is input_dtype
    error = (got[0].float() - want).norm() / want.norm()
    assert error < 2e-5 if keeps else 1e-4 < error < 1e-2


class _Packed(nn.Linear):
    """Like a packed GGUF or MXFP4 layer: reading `weight` unpacks the whole matrix."""
    _unsloth_mxfp4_packed_linear = True
    compute_dtype = BF16
    reads = 0

    @property
    def weight(self):
        type(self).reads += 1
        return self.packed

    def forward(self, x):
        return x @ self.packed.t()


@pytest.mark.parametrize("hook", [False, True])
def test_a_packed_base_is_not_unpacked_to_ask(first, hook):
    layer, x = _layer(size=0.1), _x(16)
    want = layer(x)
    base = object.__new__(_Packed)
    nn.Module.__init__(base)
    base.in_features, base.out_features = K, N
    base.register_buffer("packed", layer.base_layer.weight.detach())
    base.register_parameter("bias", None)
    if hook:
        base._unsloth_lora_add = lambda x: lambda delta: torch.addmm(delta, x, base.packed.t())
    layer.base_layer = base
    _Packed.reads = 0
    got = layer(x)
    assert _Packed.reads == 0
    assert first == [True, hook]
    assert (got.float() - want.float()).norm() < 0.01 * want.float().norm()


class _Gguf(_Packed):
    _unsloth_gguf_packed_linear = True

    def _unsloth_lora_add(self, x):
        return lambda delta: torch.addmm(delta, x, self.packed.t())


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_one_token_through_a_packed_gguf_layer_adds_the_lora_as_the_prompt_does(first, core, rows):
    layer = _layer().eval()
    base = object.__new__(_Gguf)
    nn.Module.__init__(base)
    base.in_features, base.out_features = K, N
    base.register_buffer("packed", layer.base_layer.weight.detach())
    base.register_parameter("bias", None)
    layer.base_layer, _Gguf.reads = base, 0
    x = _x(16).reshape(-1, 1, K)[:rows]
    with torch.inference_mode():
        want = layer.train()(x)
        got = layer.eval()(x)
        core._DECODE_LORA_FIRST = False
        old = layer(x)
    assert torch.equal(got, want) and not torch.equal(old, want)
    assert _Gguf.reads == 0 and first == [True, True, False]


def test_compiled_step_gives_the_same_gradients():
    if COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    layer, x = _layer(), _x(32)
    want = _grads(layer, x)
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    compiled.parameters = layer.parameters
    for a, b in zip(_grads(compiled, x), want):
        assert (a.float() - b.float()).norm() <= 0.01 * b.float().norm()


@pytest.mark.parametrize("adapters", [1, 2])
def test_every_layer_of_a_compiled_split_chain_takes_the_fast_path(adapters):
    layers, x = [_layer(size=s) for s in (1e-4, 2e-4, 4e-4)], _x(32)
    for layer in layers:
        if adapters == 2:
            _two_adapters(layer)
        _placed(layer)
    chain = nn.Module()
    chain.layers = nn.ModuleList(layers)
    chain.forward = lambda x: torch.stack([layer(x) for layer in layers])
    want = _grads(chain, x)
    compiled = torch.compile(chain, backend="aot_eager", fullgraph=True)
    compiled.parameters = chain.parameters
    got = _grads(compiled, x)
    if not COMPILED_KEEPS_PEFTS_ORDER:
        for a, b in zip(got[0], want[0]):
            assert torch.equal(a, b)  # PEFT's order gives other bits
    for a, b in zip(got, want):
        assert (a.float() - b.float()).norm() <= 0.01 * b.float().norm()


@pytest.mark.parametrize("adapters", [1, 2])
def test_every_layer_of_a_compiled_chain_writes_all_products_to_one_buffer(monkeypatch, adapters):
    if COMPILED_KEEPS_PEFTS_ORDER:
        pytest.skip("this torch keeps PEFT's order while compiling")
    from torch._inductor.select_algorithm import extern_kernels

    # Not one layer three times: every layer has its own weights in the graph.
    layers, x, in_place = [_layer(size=s) for s in (1e-4, 2e-4, 4e-4)], _x(32), []
    if adapters == 2:
        for layer in layers:
            _two_adapters(layer)
    chain = nn.Module()
    chain.layers = nn.ModuleList(layers)
    chain.forward = lambda x: torch.cat([torch.tanh(layer(x)) for layer in layers], -1)
    want, real = _grads(chain, x), extern_kernels.addmm

    def addmm(out_, *args, out, **kwargs):
        in_place.append(out is out_)
        return real(out_, *args, out=out, **kwargs)

    monkeypatch.setattr(extern_kernels, "addmm", addmm)
    compiled = torch.compile(chain, fullgraph=True)
    compiled.parameters = chain.parameters
    with torch.compiler.config.patch(cache_key_tag=f"test-{time.time_ns()}"):
        with torch.no_grad():
            compiled(x)
        assert sum(in_place) == adapters * len(layers)
        got = _grads(compiled, x)
    for a, b in zip(got, want):
        assert (a.float() - b.float()).norm() <= 0.01 * b.float().norm()


def _read_after(a, x, w):
    term = a @ x
    return torch.addmm(term, x, w) + term.float(), torch.addmm(a, x, w)


def _residual(a, x, w):
    h = a @ x
    return h + h @ w, torch.addmm(x @ w, w, a)


def _own_operand(a, x, w):
    t = a @ x
    return torch.addmm(t, t, w), a @ w


def _own_transpose(a, x, w):
    t = a @ x
    return torch.addmm(t, w, t.t()), a @ w


def _three(a, x, w):
    return torch.addmm(torch.addmm(a @ x, x, w), w, a), a @ w


def _three_middle_read_after(a, x, w):
    middle = torch.addmm(a @ x, x, w)
    return torch.addmm(middle, w, a) + middle.float(), a @ w


def _three_first_read_after(a, x, w):
    first = a @ x
    return torch.addmm(torch.addmm(first, x, w), w, a) + first.float(), a @ w


def _three_middle_seen_through_a_view(a, x, w):
    middle = torch.addmm(a @ x, x, w)
    return torch.addmm(middle, w, a), middle.t()


def _three_first_is_an_operand(a, x, w):
    first = a @ x
    return torch.addmm(torch.addmm(first, x, w), first.t(), a), a @ w


def _plain(a, x, w):  # its backward has a product that wants the buffer of the finished one
    return torch.addmm(a @ x, x, w), a @ w


@pytest.mark.parametrize("dtype", [torch.float32, BF16])
@pytest.mark.parametrize("f", [
    _plain, _read_after, _residual, _own_operand, _own_transpose, _three, _three_middle_read_after,
    _three_first_read_after, _three_middle_seen_through_a_view, _three_first_is_an_operand,
])
def test_compiled_products_give_the_values_of_eager(f, dtype):
    inputs = [t.requires_grad_() for t in torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(3)).to(dtype).unbind()]
    before = [t.detach().clone() for t in inputs]

    def run(f):
        out = f(*inputs)
        dy = [torch.randn(y.shape, generator=torch.Generator().manual_seed(4)).to(y.dtype) for y in out]
        return [*(y.detach().clone() for y in out), *torch.autograd.grad(out, inputs, dy)]

    want = run(f)
    with torch.compiler.config.patch(cache_key_tag=f"test-{time.time_ns()}"):
        got = run(torch.compile(f, fullgraph=True))
    tolerance = {"rtol": 0, "atol": 0.3} if dtype is BF16 else {"rtol": 1e-4, "atol": 1e-4}
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, **tolerance)
    assert all(torch.equal(t, b) for t, b in zip(inputs, before))


def test_the_generated_module_keeps_its_name():
    globals_ = LoraLinear.forward.__globals__
    assert vars(sys.modules[globals_["__name__"]]) is globals_


def test_an_unknown_source_is_left_alone():
    source = "def unsloth_forward(self, x, *args, **kwargs):\n    return x\n"
    assert _patch_lora_first(source) == source
