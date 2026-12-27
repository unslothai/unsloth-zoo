# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The experts of a few rows ask unsloth's one-read kernels first and keep their own kernels otherwise."""

import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
pytest.importorskip("triton")
import torch

from unsloth_zoo.gguf_kernels import GGMLType, ops
from unsloth_zoo.temporary_patches import moe_routed as MR

N, K, SLOTS = 8, 64, 4


def _table():
    ones = torch.ones(4 * N)
    return {
        "w": torch.zeros(4 * N * K // 2, dtype = torch.uint8), "a": ones, "a2": ones, "c2": ones, "off": torch.zeros(1),
        "lut": torch.zeros(16), "N": N, "K": K, "blocksize": 64, "blocksize2": 256, "nested": False, "stacked": True,
        "bias": None, "bias_kind": 0,
    }


@pytest.fixture
def old(monkeypatch):
    launched = []
    monkeypatch.setattr(MR, "_fast_launch", lambda kernel, *args, **kwargs: launched.append(kernel))
    return launched


class Native:
    """unsloth.kernels.nf4_experts_cuda as the hooks see it."""

    def __init__(self, takes, runs):
        self.takes, self.runs, self.calls = lambda table, slots, x: takes, runs, []

    def gate_up(self, *args):
        self.calls.append(("gate_up", args))
        return self.runs

    def down(self, *args):
        self.calls.append(("down", args))
        return self.runs


def _both(lora = None):
    x, idx = torch.zeros(2, K), torch.zeros(SLOTS, dtype = torch.long)
    MR._gate_up(x, idx, _table(), 2, lora, 1.7, 7.0, torch.empty(SLOTS, N // 2), MR.ACT_SILU, False)
    MR._down(torch.zeros(SLOTS, K), idx, torch.ones(2, 2), False, _table(), 2, lora, torch.empty(2, N))


@pytest.mark.parametrize("takes, runs, native_calls, old_calls", [(True, True, 2, 0), (True, False, 2, 2), (False, True, 0, 2)])
def test_the_old_kernels_run_only_when_the_new_ones_did_not(old, monkeypatch, takes, runs, native_calls, old_calls):
    native = Native(takes, runs)
    monkeypatch.setattr(MR, "_NATIVE", native)
    _both()
    assert (len(native.calls), len(old)) == (native_calls, old_calls)
    assert old == [MR._routed_gate_up_kernel, MR._routed_down_kernel][:old_calls]


def test_a_lora_reaches_the_new_kernels_with_its_strides(old, monkeypatch):
    native = Native(True, True)
    monkeypatch.setattr(MR, "_NATIVE", native)
    second = torch.zeros(4, 3, N)  # [experts, rank, rows]
    H = torch.zeros(SLOTS, 3)
    _both((second.transpose(1, 2), H, 0.5))
    for name, args in native.calls:
        lora = args[4] if name == "gate_up" else args[6]
        B, down, scaling, rank, strides, kind = lora
        assert B.shape == (4, N, 3) and down is H and (scaling, rank, kind) == (0.5, 3, 0)
        assert strides == (3 * N, 1, N)
    assert [name for name, _ in native.calls] == ["gate_up", "down"] and not old


@pytest.mark.parametrize("change, taken", [
    ({}, True), ({"slots": 65}, False), ({"runs": False}, False), ({"limit": 4}, False), ({"dtype": torch.float32}, False),
    ({"own_gate": True}, False), ({"experts": 1000, "slots": 321}, False),
])
def test_two_slots_per_expert_at_most_go_to_the_new_kernels(monkeypatch, change, taken):
    monkeypatch.setattr(MR, "_NATIVE", Native(change.get("runs", True), True))
    monkeypatch.setattr(MR, "NF4_MAX_SLOTS", change.get("limit"))
    state = {"E": change.get("experts", 32), "gate_up": _table(), "down": _table(), "own_gate": change.get("own_gate", False)}
    x = torch.zeros(2, K, dtype = change.get("dtype", torch.bfloat16))
    assert MR._native_takes_more(state, change.get("slots", 64), x) is taken


def test_an_older_unsloth_keeps_the_old_kernels(old, monkeypatch):
    monkeypatch.setattr(MR, "_NATIVE", None)
    monkeypatch.setattr(ops, "_FEW_ROWS", None)
    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(__path__ = []))
    monkeypatch.setitem(sys.modules, "unsloth.kernels", None)
    _both()
    assert len(old) == 2 and MR._NATIVE is False
    assert ops._few_rows(SimpleNamespace(is_cuda = True), GGMLType.Q4_K, (4, N, 256)) is None
    assert ops._FEW_ROWS is False


@pytest.mark.parametrize("runs", [True, False])
@pytest.mark.parametrize("with_addend", [True, False])
def test_packed_experts_ask_first(monkeypatch, runs, with_addend):
    calls = []

    def grouped_rows(x, packed, kind, shape, counts, addend, out):
        calls.append((kind, shape, counts.dtype, addend))
        return bool(runs and out.fill_(3.0) is not None)

    monkeypatch.setattr(ops, "_few_rows", lambda x, kind, shape: SimpleNamespace(grouped_rows = grouped_rows))
    from unsloth_zoo.gguf_kernels.testing import random_packed
    packed = torch.stack([random_packed(GGMLType.Q4_K, N, 256, seed = e, special = False).reshape(-1) for e in range(2)])
    x, addend = torch.randn(3, 256), torch.ones(3, N) if with_addend else None
    before = ops.GROUPED_ADDEND_STATS["kernel"]
    out = ops._grouped_impl(x, packed, GGMLType.Q4_K, (2, N, 256), torch.tensor([1, 2]), True, addend)
    assert calls == [(int(GGMLType.Q4_K), (2, N, 256), torch.int32, addend)]
    assert (out == 3.0).all().item() is runs
    if runs:
        assert ops.GROUPED_ADDEND_STATS["kernel"] == before + with_addend
    # The backward pass multiplies by the other side of the weight and keeps its kernels.
    ops._grouped_impl(torch.randn(3, N), packed, GGMLType.Q4_K, (2, N, 256), torch.tensor([1, 2]), False)
    assert len(calls) == 1
