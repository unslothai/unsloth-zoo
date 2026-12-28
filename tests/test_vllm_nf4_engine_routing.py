# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys
import types

import pytest
import torch

from unsloth_zoo import vllm_nf4


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VLLM_NF4_KERNELS", raising = False)
    vllm_nf4._reset()
    yield
    vllm_nf4._reset()


def _route_on(monkeypatch, capability, env = None, kernels = ("k",), hip = None, name = "a card"):
    if env is not None:
        monkeypatch.setenv("UNSLOTH_VLLM_NF4_KERNELS", env)
    monkeypatch.setattr(vllm_nf4, "_KERNELS", kernels)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device = None: name)
    vllm_nf4._reset()
    return vllm_nf4._route(torch.device("cuda", 0))


def test_an_unknown_card_routes_by_its_architecture(monkeypatch):
    assert _route_on(monkeypatch, (8, 0)) is vllm_nf4._a100_route
    for capability in ((7, 5), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
        assert _route_on(monkeypatch, capability) is None, capability


@pytest.mark.parametrize("name,capability", [("Tesla T4", (7, 5)), ("NVIDIA GeForce RTX 5060 Ti", (12, 0))])
def test_t4_and_rtx_50_take_the_base_in_one_launch(monkeypatch, name, capability):
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda *a: None)
    route = _route_on(monkeypatch, capability, name = name)
    assert [route(3072, 3072, m) for m in (1, 2, 32, 33)] == [vllm_nf4._ONE_LAUNCH] * 3 + [None]
    assert _route_on(monkeypatch, capability, name = name, env = "0") is None
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", False)  # an older unsloth beside this zoo
    assert route(3072, 3072, 1) is None


@pytest.mark.parametrize("name,capability,kept", [
    ("NVIDIA GeForce RTX 3060", (8, 6), ()),
    ("NVIDIA GeForce RTX 3080 Laptop GPU", (8, 6), ()),
    ("NVIDIA GeForce RTX 4060 Ti", (8, 9), (2, 3)),
    ("NVIDIA GeForce RTX 4070 Laptop GPU", (8, 9), (2, 3)),
    ("NVIDIA GeForce RTX 4080", (8, 9), ()),
    ("NVIDIA GeForce RTX 4090", (8, 9), ()),
    ("NVIDIA A10", (8, 6), ()),
    ("NVIDIA L4", (8, 9), (1, 2, 3)),
    ("NVIDIA L40S", (8, 9), (1,)),
])
def test_rtx_30_and_40_chips_take_the_base_in_one_launch(monkeypatch, name, capability, kept):
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda *a: None)
    route = _route_on(monkeypatch, capability, name = name)
    for rows in range(1, 34):
        assert route(3072, 8192, rows) == (None if rows in kept or rows > 32 else vllm_nf4._ONE_LAUNCH), rows
    assert _route_on(monkeypatch, capability, name = name, env = "0") is None
    assert _route_on(monkeypatch, capability, name = name, env = "1") is vllm_nf4._a100_route
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", False)
    assert route(3072, 8192, 8) is None


def test_other_cards_of_these_chips_keep_the_package(monkeypatch):
    for name in ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA GeForce RTX 2080 Ti"):
        assert _route_on(monkeypatch, (12, 0), name = name) is None, name


@pytest.mark.parametrize("name,capability", [
    ("NVIDIA L40", (8, 9)), ("NVIDIA RTX 6000 Ada Generation", (8, 9)),
    ("NVIDIA A10G", (8, 6)), ("NVIDIA A40", (8, 6)), ("NVIDIA RTX A6000", (8, 6)),
])
def test_untimed_professional_cards_keep_the_package(monkeypatch, name, capability):
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda *a: None)
    assert _route_on(monkeypatch, capability, name = name) is None
    assert _route_on(monkeypatch, capability, name = name, env = "1") is vllm_nf4._a100_route


@pytest.mark.parametrize("stand_in", [True, False])
def test_without_the_package_one_launch_takes_its_rows(monkeypatch, stand_in):
    ours, a100 = vllm_nf4._ONE_LAUNCH, vllm_nf4._a100_route
    monkeypatch.setitem(sys.modules, "bitsandbytes", types.SimpleNamespace(__unsloth_shim__ = stand_in))
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda *a: None)
    package = ours if stand_in else None
    assert [vllm_nf4._choice(vllm_nf4._rtx_40_route, 3072, 3072, m) for m in (1, 2, 3, 32, 33)] == [ours, package, package, ours, None]
    assert vllm_nf4._choice(a100, 4096, 4096, 1) == vllm_nf4._GEMV
    assert a100(16384, 4096, 1) is None and vllm_nf4._choice(a100, 16384, 4096, 1) == package


@pytest.mark.parametrize("name,capability,serves", [
    ("Tesla T4", (7, 5), True), ("NVIDIA GeForce RTX 3090", (8, 6), True), ("NVIDIA GeForce RTX 4060 Ti", (8, 9), True),
    ("NVIDIA GeForce RTX 5060 Ti", (12, 0), True), ("NVIDIA A100-SXM4-40GB", (8, 0), True), ("NVIDIA A100-PCIE-40GB", (8, 0), True), ("NVIDIA L4", (8, 9), True),
    ("NVIDIA A10", (8, 6), True), ("NVIDIA A10G", (8, 6), False), ("NVIDIA L40S", (8, 9), False), ("NVIDIA A40", (8, 6), False),
    ("NVIDIA H100", (9, 0), False), ("NVIDIA GeForce RTX 5070 Ti Laptop GPU", (12, 0), True),
    ("NVIDIA GeForce RTX 2050", (8, 6), False), ("NVIDIA GeForce RTX 4090 D", (8, 9), True),
    ("NVIDIA GeForce RTX 4090 Laptop GPU", (8, 9), True), ("NVIDIA GeForce RTX 3080 Ti Laptop GPU", (8, 6), True),
    ("NVIDIA A100 80GB PCIe", (8, 0), True), ("NVIDIA A100-SXM4-80GB", (8, 0), True),
    ("NVIDIA A100X", (8, 0), False),
])
def test_vllm_does_without_bitsandbytes_only_on_the_listed_series(monkeypatch, name, capability, serves):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda *a: None)
    _route_on(monkeypatch, capability, name = name, env = "auto")
    assert vllm_nf4.serves_without_bitsandbytes() is serves
    for env in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_VLLM_NF4_KERNELS", env)
        assert vllm_nf4.serves_without_bitsandbytes() is (serves and env == "1" and "A100" in name)
    monkeypatch.setenv("UNSLOTH_VLLM_NF4_KERNELS", "auto")
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", False)
    assert vllm_nf4.serves_without_bitsandbytes() is False


@pytest.mark.parametrize("answer", ["written", "refused", "error"])
def test_one_launch_or_the_package(monkeypatch, answer):
    states = {0: types.SimpleNamespace(shape = (4, 64)), 1: types.SimpleNamespace(shape = (2, 64))}

    def ours(x, W, qs, out):
        if answer == "error":
            raise RuntimeError("no launch")
        return None if answer == "refused" else out.fill_(7)

    package = types.SimpleNamespace(matmul_4bit = lambda x, w, state: torch.full((x.shape[0], state.shape[0]), 5, dtype = x.dtype))
    monkeypatch.setitem(sys.modules, "bitsandbytes", package)
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", ours)
    monkeypatch.setattr(vllm_nf4, "_KERNELS", (None, None, None, None))
    monkeypatch.setattr(vllm_nf4, "_route", lambda device: vllm_nf4._one_launch_route)
    monkeypatch.setattr(vllm_nf4, "_shard_ok", lambda *a: True)
    weight = torch.zeros(192, 1, dtype = torch.uint8)
    weight.bnb_quant_state = states

    class Card(torch.Tensor):
        is_cuda = True

    x, out = torch.randn(3, 64, dtype = torch.float16).as_subclass(Card), torch.empty(3, 6, dtype = torch.float16)
    monkeypatch.setattr(vllm_nf4, "_DEVICE_ROUTES", {})
    vllm_nf4._apply_nf4(x, weight, torch.tensor([0, 128, 192]), out)
    assert torch.equal(out, torch.full_like(out, 7 if answer == "written" else 5))


@pytest.mark.parametrize("stand_in", [True, False])
@pytest.mark.parametrize("rows,by_package", [(1, False), (2, True), (3, True), (4, False), (32, False)])
def test_every_layer_of_a_chain_takes_our_kernel_without_the_package(monkeypatch, rows, by_package, stand_in):
    package = types.SimpleNamespace(
        __unsloth_shim__ = stand_in, matmul_4bit = lambda x, w, state: torch.full((x.shape[0], state.shape[0]), 5, dtype = x.dtype),
    )
    monkeypatch.setitem(sys.modules, "bitsandbytes", package)
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda x, W, qs, out: out.fill_(7))
    monkeypatch.setattr(vllm_nf4, "_KERNELS", (None, None, None, None))
    monkeypatch.setattr(vllm_nf4, "_route", lambda device: vllm_nf4._rtx_40_route)
    monkeypatch.setattr(vllm_nf4, "_shard_ok", lambda *a: True)
    monkeypatch.setattr(vllm_nf4, "STATS", dict.fromkeys(vllm_nf4.STATS, 0))

    class Card(torch.Tensor):
        is_cuda = True

    sizes = (64, 64, 128, 64, 64)
    x = torch.randn(rows, 64, dtype = torch.float16).as_subclass(Card)
    for size in sizes:
        weight = torch.zeros(size * 32, 1, dtype = torch.uint8)
        weight.bnb_quant_state = {0: types.SimpleNamespace(shape = (size, 64))}
        vllm_nf4._apply_nf4(x, weight, torch.tensor([0, size * 32]), torch.empty(rows, size, dtype = torch.float16))
    used = "bnb" if by_package and not stand_in else "one_launch"
    assert {k: v for k, v in vllm_nf4.STATS.items() if v} == {used: len(sizes)}


def test_kill_switch_and_force(monkeypatch):
    assert _route_on(monkeypatch, (8, 0), env = "0") is None
    assert _route_on(monkeypatch, (8, 9), env = "1") is vllm_nf4._a100_route


def test_kill_switch_accepts_false_words(monkeypatch):
    for env in ("false", "off", "no", " False "):
        assert _route_on(monkeypatch, (8, 0), env = env) is None, env
    assert _route_on(monkeypatch, (8, 0), env = "auto") is vllm_nf4._a100_route


def test_force_accepts_true_words(monkeypatch):
    for env in ("true", "on", "yes", " TRUE "):
        assert _route_on(monkeypatch, (8, 9), env = env) is vllm_nf4._a100_route, env


def test_no_kernels_no_route(monkeypatch):
    assert _route_on(monkeypatch, (8, 0), kernels = False) is None


def test_rocm_never_routes(monkeypatch):
    monkeypatch.setattr(vllm_nf4, "_KERNELS", None)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    assert vllm_nf4._load_kernels() is False
    vllm_nf4._KERNELS = None


def test_unrouted_is_the_plugins_loop(monkeypatch):
    calls = []

    def matmul_4bit(x, w, state):
        calls.append((x, w.shape, state))
        return torch.full((x.shape[0], state.shape[0]), float(len(calls)), dtype = x.dtype)

    monkeypatch.setitem(sys.modules, "bitsandbytes", types.SimpleNamespace(matmul_4bit = matmul_4bit))
    states = {0: types.SimpleNamespace(shape = (4, 8)), 1: types.SimpleNamespace(shape = (2, 8))}
    weight = torch.zeros(24, 1, dtype = torch.uint8)
    weight.bnb_quant_state = states
    offsets = torch.tensor([0, 16, 24])
    x = torch.randn(3, 8)
    out = torch.empty(3, 6)
    vllm_nf4._apply_nf4(x, weight, offsets, out)
    assert [c[1] for c in calls] == [(1, 16), (1, 8)]
    assert torch.equal(out[:, :4], torch.ones(3, 4)) and torch.equal(out[:, 4:], torch.full((3, 2), 2.0))
    assert vllm_nf4.STATS["bnb"] >= 2


def test_a100_shape_rules():
    r = vllm_nf4._a100_route
    G, W, D = vllm_nf4._GEMV, vllm_nf4._GEMV_WIDE, vllm_nf4._DEQUANT
    assert [r(2048, 2048, m) for m in (1, 2, 4, 8, 16, 64)] == [G, G, G, G, D, D]
    assert [r(1024, 2048, m) for m in (1, 4, 8, 32)] == [G, G, G, D]
    assert [r(6144, 2048, m) for m in (1, 4, 8, 16)] == [G, G, D, D]
    assert [r(2048, 6144, m) for m in (1, 4, 5, 8)] == [G, G, W, G]
    # K = 2560: a quarter or more of the GEMV's K tiles is padding: bitsandbytes until dequantize pays.
    assert [r(2048, 2560, m) for m in (1, 2, 4, 5, 8, 16)] == [None, None, None, D, D, D]
    assert r(4096, 2560, 4) is None and r(5120, 5120, 4) == G
    assert r(12288, 4096, 1) is None and r(12288, 4096, 16) is None and r(12288, 4096, 4) == G
    assert r(4096, 4096, 6) == W and r(1024, 1024, 5) == W and r(1024, 1024, 6) == G
    assert r(2048, 2048, 65) is None and r(2048, 2048, 4096) is None


def test_vllm_utils_wires_the_op():
    import inspect
    from unsloth_zoo import vllm_utils
    source = inspect.getsource(vllm_utils)
    assert "from .vllm_nf4 import apply_nf4 as _unsloth_apply_nf4" in source
    assert "apply_bnb_4bit = _unsloth_apply_nf4() or apply_bnb_4bit" in source
