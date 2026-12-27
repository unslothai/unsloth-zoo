# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import subprocess
import sys

import pytest
import torch

ops = pytest.importorskip("unsloth_zoo.gguf_kernels.ops")
if ops._tk is None:
    pytest.skip("the GGUF Triton kernels and the cached launcher need Triton installed", allow_module_level = True)
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, ggml_packed_bytes


def _capture(monkeypatch, fast):
    calls = []
    monkeypatch.setattr(ops, "_GGUF_FAST_LAUNCH", fast)
    monkeypatch.setattr(ops, "_fast_launch", lambda *a, **k: calls.append(("fast", a, k)))

    class _Kernel:
        def __getitem__(self, grid):
            return lambda *a, **k: calls.append(("full", (grid,) + a, k))

    monkeypatch.setattr(ops._tk, "dequantize_kernel", _Kernel())
    monkeypatch.setattr(ops, "_table", lambda device: torch.zeros(4, dtype = torch.int8))
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return calls


@pytest.mark.parametrize("fast", [True, False])
def test_decode_launch_route(monkeypatch, fast):
    calls = _capture(monkeypatch, fast)
    packed = torch.zeros(ggml_packed_bytes(T.Q4_K, (8, 256)), dtype = torch.uint8)
    out = ops._dequant_triton(packed, int(T.Q4_K), (8, 256), torch.float16)
    assert out.shape == (8, 256) and len(calls) == 1
    kind, args, kwargs = calls[0]
    assert kind == ("fast" if fast else "full")
    if fast:
        kernel, grid, rt, constexprs, device, outs = args
        assert rt[0] is packed and rt[1] is out and outs == (out,)
        assert kwargs == dict(num_warps = 4, enable_fp_fusion = False)
        assert list(constexprs) == ["TYPE", "QK", "BS", "BLOCK_R", "NB", "SPLIT", "PAIR_Q4_K"]


def test_constexprs_follow_the_runtime_arguments():
    # Constexprs last, in order, else the slow launch runs.
    import inspect
    kernel = ops._tk.dequantize_kernel
    names = list(inspect.signature(getattr(kernel, "fn", kernel)).parameters)
    assert names[6:] == ["TYPE", "QK", "BS", "BLOCK_R", "NB", "SPLIT", "PAIR_Q4_K"]


def _card(monkeypatch, arch, name):
    monkeypatch.setattr(ops, "_DENSE_Q4_K", True)
    monkeypatch.setattr(ops, "_DENSE_Q4_K_CARDS", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: arch)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device = None: name)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fmt,dtype", [(T.Q4_K, torch.float16), (T.Q4_K, torch.bfloat16), (T.Q4_K, torch.float32), (T.Q5_K, torch.float16)])
def test_dense_q4_k_pairs(monkeypatch, enabled, fmt, dtype):
    calls = _capture(monkeypatch, True)
    _card(monkeypatch, (8, 6), "NVIDIA GeForce RTX 3090")
    monkeypatch.setattr(ops, "_DENSE_Q4_K", enabled)
    monkeypatch.setattr(ops, "_cuda_table", lambda index: None)
    for large, shape in enumerate(((2**17 - 1, 256), (2**17, 256))):
        calls.clear()
        packed = torch.zeros(ggml_packed_bytes(fmt, shape), dtype = torch.uint8)
        ops._dequant_triton(packed, int(fmt), shape, dtype)
        ops._dequant_traced(packed, int(fmt), shape, dtype)
        expected = bool(large) and enabled and fmt == T.Q4_K and dtype != torch.float32
        assert calls[0][1][3]["PAIR_Q4_K"] == calls[1][2]["PAIR_Q4_K"] == expected


@pytest.mark.parametrize("arch,name,taken", [
    ((7, 5), "Tesla T4", True),
    ((8, 6), "NVIDIA GeForce RTX 3090", True),
    ((8, 9), "NVIDIA GeForce RTX 4060 Ti", True),
    ((12, 0), "NVIDIA GeForce RTX 5060 Ti", True),
    ((12, 0), "NVIDIA RTX PRO 6000 Blackwell Server Edition", False),
    ((8, 0), "NVIDIA A100-SXM4-40GB", False),
    ((9, 0), "NVIDIA H100 80GB HBM3", False),
    ((10, 0), "NVIDIA B200", False),
])
def test_only_timed_cards_take_the_new_branch(monkeypatch, arch, name, taken):
    _card(monkeypatch, arch, name)
    assert ops._dense_q4_k(T.Q4_K, torch.float16, 2**25, 0) is taken


def test_every_layer_of_a_chain_takes_the_new_branch(monkeypatch):
    calls = _capture(monkeypatch, True)
    _card(monkeypatch, (12, 0), "NVIDIA GeForce RTX 5060 Ti")
    monkeypatch.setattr(ops, "_triton_ok", lambda t: True)
    monkeypatch.setattr(ops, "_fused_ok", lambda x, ggml_type: False)
    x = y = torch.zeros(2, 256, dtype = torch.float16, requires_grad = True)
    for shape in ((2**17, 256), (256, 2**17)) * 2:
        y = ops.gguf_linear(y, torch.zeros(ggml_packed_bytes(T.Q4_K, shape), dtype = torch.uint8), T.Q4_K, shape)
    y.sum().backward()
    assert x.grad is not None
    assert [(kind, args[3]["PAIR_Q4_K"]) for kind, args, _ in calls] == [("fast", True)] * 8


def test_both_branches_write_the_same_bits(tmp_path):
    pytest.importorskip("triton", minversion = "3.8")
    script = tmp_path / "bits.py"
    script.write_text(_BITS)
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, str(script)], env = env, capture_output = True, text = True, timeout = 300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


_BITS = """
import contextlib
import torch
from unsloth_zoo.gguf_kernels import GGMLType as T, dequantize_reference, ops
from unsloth_zoo.gguf_kernels.testing import random_packed

torch.cuda.device = lambda *a: contextlib.nullcontext()
torch.cuda.get_device_capability = lambda *a: (8, 6)
ops._GGUF_FAST_LAUNCH = False
kernel, taken = ops._tk.dequantize_kernel, []

class Record:
    def __getitem__(self, grid):
        return lambda *a, **k: (taken.append(k["PAIR_Q4_K"]), kernel[grid](*a, **k))

ops._tk.dequantize_kernel = Record()
for rows in (1, 15, 16, 17, 33):
    for K in (256, 1280):
        packed = random_packed(T.Q4_K, rows + 3, K, seed = rows)[3:]
        want = dequantize_reference(packed, T.Q4_K, (rows, K), torch.float16)
        for ops._DENSE_Q4_K_MIN in (rows * K + 1, rows * K):
            got = ops._dequant_triton(packed, int(T.Q4_K), (rows, K), torch.float16)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (rows, K, taken[-1])
assert taken == [False, True] * 10, taken
"""
