# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fmt,dtype", [(T.Q4_K, torch.float16), (T.Q4_K, torch.bfloat16), (T.Q4_K, torch.float32), (T.Q5_K, torch.float16)])
def test_dense_q4_k_pairs(monkeypatch, enabled, fmt, dtype):
    calls = _capture(monkeypatch, True)
    monkeypatch.setattr(ops, "_DENSE_Q4_K", enabled)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 6))
    monkeypatch.setattr(ops, "_cuda_table", lambda index: None)
    for large, shape in enumerate(((2**17 - 1, 256), (2**17, 256))):
        calls.clear()
        packed = torch.zeros(ggml_packed_bytes(fmt, shape), dtype = torch.uint8)
        ops._dequant_triton(packed, int(fmt), shape, dtype)
        ops._dequant_traced(packed, int(fmt), shape, dtype)
        expected = bool(large) and enabled and fmt == T.Q4_K and dtype != torch.float32
        assert calls[0][1][3]["PAIR_Q4_K"] == calls[1][2]["PAIR_Q4_K"] == expected
