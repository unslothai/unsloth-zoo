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


def test_only_a100_routes_by_default(monkeypatch):
    assert _route_on(monkeypatch, (8, 0)) is vllm_nf4._a100_route
    for capability in ((8, 9), (7, 5), (9, 0), (10, 0), (12, 0), (8, 6)):
        assert _route_on(monkeypatch, capability) is None, capability


def test_rtx_4090_routes_by_name(monkeypatch):
    card = "NVIDIA GeForce RTX 4090"
    assert _route_on(monkeypatch, (8, 9), name = card) is vllm_nf4._rtx_4090_route
    assert _route_on(monkeypatch, (8, 9), name = card, env = "1") is vllm_nf4._a100_route
    assert _route_on(monkeypatch, (8, 9), name = card, env = "0") is None
    for other in ("NVIDIA L4", "NVIDIA GeForce RTX 4060", card + " Laptop GPU", card + " D"):
        assert _route_on(monkeypatch, (8, 9), name = other) is None, other


@pytest.mark.parametrize("name,capability", [("Tesla T4", (7, 5)), ("NVIDIA GeForce RTX 5060 Ti", (12, 0))])
def test_t4_and_rtx_50_take_the_base_in_one_launch(monkeypatch, name, capability):
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda *a: None)
    route = _route_on(monkeypatch, capability, name = name)
    assert [route(3072, 3072, m) for m in (1, 2, 32, 33)] == [vllm_nf4._ONE_LAUNCH] * 3 + [None]
    assert _route_on(monkeypatch, capability, name = name, env = "0") is None
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", False)  # an older unsloth beside this zoo
    assert route(3072, 3072, 1) is None


def test_rtx_3060_only_multirow_decode(monkeypatch):
    card = "NVIDIA GeForce RTX 3060"
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", lambda *a: None)
    route = _route_on(monkeypatch, (8, 6), name = card)
    assert route is not None
    for rows in range(34):
        expected = vllm_nf4._ONE_LAUNCH if 2 <= rows <= 16 else None
        assert route(3072, 8192, rows) == expected
    assert _route_on(monkeypatch, (8, 6), name = card, env = "0") is None
    assert _route_on(monkeypatch, (8, 6), name = card, env = "1") is vllm_nf4._a100_route
    for other in (card + " Ti", card + " Laptop GPU", "NVIDIA A10", "NVIDIA GeForce RTX 3090"):
        assert _route_on(monkeypatch, (8, 6), name = other, env = "auto") is None
    monkeypatch.setattr(vllm_nf4, "_BASE_LINEAR", False)
    assert route(3072, 8192, 8) is None


def test_other_cards_of_these_chips_keep_the_package(monkeypatch):
    for name in ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA GeForce RTX 2080 Ti", "NVIDIA L4", "NVIDIA GeForce RTX 3090"):
        assert _route_on(monkeypatch, (12, 0), name = name) is None, name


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


def test_rtx_4090_routes_measured_shapes_only():
    r = vllm_nf4._rtx_4090_route
    G, W, D = vllm_nf4._GEMV, vllm_nf4._GEMV_WIDE, vllm_nf4._DEQUANT
    assert [r(4096, 4096, m) for m in (1, 2, 4, 8, 16)] == [None, G, G, W, D]
    assert [r(1024, 4096, m) for m in (1, 2, 4, 8, 16)] == [G, G, G, G, D]
    assert [r(14336, 4096, m) for m in (1, 2, 4, 8, 16)] == [None, G, G, W, None]
    narrow = [(2048, 2048), (256, 2048), (512, 3584), (2304, 2304), (1024, 2304), (1536, 1536), (256, 1536)]
    assert [r(*shape, 16) for shape in narrow] == [W] * 7
    assert r(3072, 8192, 2) is None and r(6144, 16384, 2) is None
    assert r(3072, 3072, 2) is None and r(3072, 3072, 4) is None
    assert [r(4096, 4096, m) for m in (3, 5, 6, 7, 9, 32, 64)] == [None] * 7
    assert r(2560, 2560, 4) is None and r(4096, 4097, 4) is None


def test_rtx_4090_kernels_fit_their_row_counts():
    for shape, kernels in vllm_nf4._RTX_4090_KERNELS.items():
        assert len(kernels) == len(vllm_nf4._ROWS), shape
        for rows, kind in zip(vllm_nf4._ROWS, kernels):
            allowed = {vllm_nf4._GEMV} if rows <= 4 else {vllm_nf4._GEMV, vllm_nf4._GEMV_WIDE, vllm_nf4._DEQUANT}
            assert kind == 0 or kind in allowed, (shape, rows)
            assert not (rows == 16 and kind == vllm_nf4._GEMV), shape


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
