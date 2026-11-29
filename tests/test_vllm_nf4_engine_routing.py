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

"""CPU checks for vllm_nf4's routing: which GPUs take Unsloth's NF4 kernels in vLLM's 4-bit layers, the kill
switch, and the bitsandbytes loop everything else keeps. The kernels themselves: test_vllm_nf4_engine_gpu.py."""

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


def _route_on(monkeypatch, capability, env = None, kernels = ("k",), hip = None):
    if env is not None:
        monkeypatch.setenv("UNSLOTH_VLLM_NF4_KERNELS", env)
    monkeypatch.setattr(vllm_nf4, "_KERNELS", kernels)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    vllm_nf4._reset()
    return vllm_nf4._route(torch.device("cuda", 0))


def test_only_a100_routes_by_default(monkeypatch):
    assert _route_on(monkeypatch, (8, 0)) is vllm_nf4._a100_route
    # L4, T4, H100, B200, RTX 50: bitsandbytes, as before.
    for capability in ((8, 9), (7, 5), (9, 0), (10, 0), (12, 0), (8, 6)):
        assert _route_on(monkeypatch, capability) is None, capability


def test_kill_switch_and_force(monkeypatch):
    assert _route_on(monkeypatch, (8, 0), env = "0") is None
    assert _route_on(monkeypatch, (8, 9), env = "1") is vllm_nf4._a100_route


def test_no_kernels_no_route(monkeypatch):
    # No unsloth / no Triton: bitsandbytes.
    assert _route_on(monkeypatch, (8, 0), kernels = False) is None


def test_rocm_never_routes(monkeypatch):
    monkeypatch.setattr(vllm_nf4, "_KERNELS", None)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    assert vllm_nf4._load_kernels() is False
    vllm_nf4._KERNELS = None


def test_unrouted_is_the_plugins_loop(monkeypatch):
    """Without a route the op body is vllm-bnb-plugin's _apply_bnb_4bit: matmul_4bit(x, W.t(), state) per shard
    into its column slice."""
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
    # Qwen3-1.7B q / k / gate / down at the decode rows GRPO captures.
    assert [r(2048, 2048, m) for m in (1, 2, 4, 8, 16, 64)] == [G, G, G, G, D, D]
    assert [r(1024, 2048, m) for m in (1, 4, 8, 32)] == [G, G, G, D]
    assert [r(6144, 2048, m) for m in (1, 4, 8, 16)] == [G, G, D, D]
    assert [r(2048, 6144, m) for m in (1, 4, 5, 8)] == [G, G, W, G]
    # K = 2560: a quarter or more of the GEMV's K tiles is padding: bitsandbytes until dequantize pays.
    assert [r(2048, 2560, m) for m in (1, 2, 4, 5, 8, 16)] == [None, None, None, D, D, D]
    assert r(4096, 2560, 4) is None and r(5120, 5120, 4) == G
    # Large weights: bitsandbytes at 1 row and past 8 rows.
    assert r(12288, 4096, 1) is None and r(12288, 4096, 16) is None and r(12288, 4096, 4) == G
    # Wide (one program over all rows) for odd rows and wide shards.
    assert r(4096, 4096, 6) == W and r(1024, 1024, 5) == W and r(1024, 1024, 6) == G
    # Prefill sizes stay on bitsandbytes.
    assert r(2048, 2048, 65) is None and r(2048, 2048, 4096) is None


def test_vllm_utils_wires_the_op():
    import inspect
    from unsloth_zoo import vllm_utils
    source = inspect.getsource(vllm_utils)
    assert "from .vllm_nf4 import apply_nf4 as _unsloth_apply_nf4" in source
    assert "apply_bnb_4bit = _unsloth_apply_nf4() or apply_bnb_4bit" in source
