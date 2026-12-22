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
    # The same architecture at other speeds: not measured, so bitsandbytes.
    for other in ("NVIDIA L4", "NVIDIA GeForce RTX 4060", card + " Laptop GPU", card + " D"):
        assert _route_on(monkeypatch, (8, 9), name = other) is None, other


def test_rtx_4090_routes_measured_shapes_only():
    r = vllm_nf4._rtx_4090_route
    G, W, D = vllm_nf4._GEMV, vllm_nf4._GEMV_WIDE, vllm_nf4._DEQUANT
    # Llama 3.1 8B: o_proj, k_proj, one MLP shard, down_proj.
    assert [r(4096, 4096, m) for m in (1, 2, 4, 8, 16)] == [None, G, G, W, D]
    assert [r(1024, 4096, m) for m in (1, 2, 4, 8, 16)] == [G, G, G, G, D]
    assert [r(14336, 4096, m) for m in (1, 2, 4, 8, 16)] == [None, G, G, W, None]
    # Slower than bitsandbytes in the sweep: 1.20x and 1.09x at 2 rows, 1.29x and 1.14x for this shape.
    assert r(3072, 8192, 2) is None and r(6144, 16384, 2) is None
    assert r(3072, 3072, 2) is None and r(3072, 3072, 4) is None
    # Row counts between the measured ones and unmeasured shapes.
    assert [r(4096, 4096, m) for m in (3, 5, 6, 7, 9, 32, 64)] == [None] * 7
    assert r(2560, 2560, 4) is None and r(4096, 4097, 4) is None


def test_rtx_4090_kernels_fit_their_row_counts():
    for shape, kernels in vllm_nf4._RTX_4090_KERNELS.items():
        assert len(kernels) == len(vllm_nf4._ROWS), shape
        for rows, kind in zip(vllm_nf4._ROWS, kernels):
            allowed = {vllm_nf4._GEMV} if rows <= 4 else {vllm_nf4._GEMV, vllm_nf4._GEMV_WIDE, vllm_nf4._DEQUANT}
            assert kind == 0 or kind in allowed, (shape, rows)
            assert not (rows == 16 and kind != 0 and kind != vllm_nf4._DEQUANT), shape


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
