# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A stack with one local expert (expert parallel, or a one-expert shard) whose dequantized copy does not fit takes the
fused MXFP4 kernel, as a multi-expert stack does once its chunk shrinks to one expert, instead of re-raising the OOM.
CPU only: the CUDA device, the dequant OOM and the fused kernel are simulated."""

import types

import pytest
import torch

import unsloth_zoo.mxfp4_stacked_experts as mse

ROWS, K, N = 5, 64, 32
EXPERT_BYTES = 1 << 20


class _CudaInputs:
    """Row count, dtype and allocation of a real tensor, on a CUDA device that the patched helpers never touch."""

    def __init__(self, rows):
        self.tensor = torch.randn(rows, K)
        self.shape = self.tensor.shape
        self.dtype = self.tensor.dtype
        self.device = torch.device("cuda", 0)

    def new_empty(self, shape):
        return self.tensor.new_empty(shape)

    def new_zeros(self, shape):
        return self.tensor.new_zeros(shape)


@pytest.fixture
def one_expert(monkeypatch):
    calls = types.SimpleNamespace(dequant = 0, fused = 0)

    def dequant(*args, **kwargs):
        calls.dequant += 1
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")

    def fused(inputs, blocks, scales, counts, trans):
        calls.fused += 1
        return torch.full((inputs.shape[0], N), 7.0)

    monkeypatch.setattr(mse, "_CHUNK_BUDGET", {})
    monkeypatch.setattr(mse, "_dequantize_chunk", dequant)
    monkeypatch.setattr(mse, "mxfp4_grouped_matmul", fused)
    monkeypatch.setattr(mse, "_fused_fallback_ok", lambda inputs, param: calls.fused_ok)
    monkeypatch.setattr(mse, "_active_grouped_mm", lambda *args, **kwargs: None)
    monkeypatch.setattr(mse, "_no_host_sync", lambda device: False)
    monkeypatch.setattr(mse, "_packed_rows_cols", lambda param: (N, K))
    monkeypatch.setattr(mse, "_expert_bytes", lambda param, dtype: EXPERT_BYTES)
    monkeypatch.setattr(mse, "_scales", lambda param: None)
    calls.fused_ok = True
    param = types.SimpleNamespace(_original_shape = (1, N, K), data = None)
    return calls, param


def _call(param):
    inputs = _CudaInputs(ROWS)
    counts = torch.tensor([ROWS])
    return mse._chunked_grouped_mm(inputs, param, counts, None, torch.float16, True)


def test_one_expert_oom_takes_the_fused_kernel(one_expert):
    calls, param = one_expert
    out = _call(param)
    assert calls.dequant == 1 and calls.fused == 1
    assert out.shape == (ROWS, N) and bool((out == 7).all())
    # The failed size is kept: the next call goes straight to the fused kernel.
    _call(param)
    assert calls.dequant == 1 and calls.fused == 2


def test_one_expert_oom_without_the_fused_kernel_still_raises(one_expert):
    calls, param = one_expert
    calls.fused_ok = False
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _call(param)
    assert calls.fused == 0
