# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Auto cutoff for the fused MXFP4 expert GEMM: 768 rows per expert on sm_120, 192 elsewhere (no GPU needed)."""

import os
import subprocess
import sys
import types

import pytest
import torch

import unsloth_zoo.mxfp4_gemm as mg
import unsloth_zoo.temporary_patches.moe_utils as mu

E = 32


@pytest.fixture
def arch(monkeypatch):
    def make(capability, rocm = False):
        monkeypatch.setattr(mg, "mxfp4_grouped_mm_available", lambda device = None: True)
        monkeypatch.setattr(mu, "_triton_grouped_mm_capability", lambda index: tuple(capability))
        monkeypatch.setattr(mu, "is_rocm_torch", lambda torch_module = None: rocm)
        monkeypatch.delenv("UNSLOTH_MXFP4_FUSED_GEMM", raising = False)
        monkeypatch.delenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", raising = False)
        return types.SimpleNamespace(device = torch.device("cuda", 0), shape = (E, 64, 2, 16))
    return make


def fused(param, rows_per_expert):
    return mu._mxfp4_fused_enabled(param, torch.bfloat16, rows_per_expert * E)


@pytest.mark.parametrize("rows", [1, 128, 191, 192, 256, 512, 767])
def test_sm120_fuses_below_768(arch, rows):
    assert fused(arch((12, 0)), rows)


@pytest.mark.parametrize("rows", [768, 1024, 4096])
def test_sm120_dequantizes_from_768(arch, rows):
    assert not fused(arch((12, 0)), rows)


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0), (10, 0), (12, 1)])
def test_other_archs_keep_192(arch, capability):
    param = arch(capability)
    assert fused(param, 191)
    assert not fused(param, 192)
    assert not fused(param, 512)


def test_rocm_keeps_192(arch):
    param = arch((12, 0), rocm = True)
    assert fused(param, 191)
    assert not fused(param, 256)


def test_env_cutoff_overrides_default(arch, monkeypatch):
    param = arch((12, 0))
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", "100")
    assert fused(param, 99)
    assert not fused(param, 256)
    param = arch((10, 0))
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", "1024")
    assert fused(param, 512)


def test_kill_switches(arch, monkeypatch):
    param = arch((12, 0))
    for mode in ("0", "dequant"):
        monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", mode)
        assert not fused(param, 256)
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "1")
    assert fused(param, 4096)


def test_default_table():
    assert mu._mxfp4_default_max_rows((12, 0)) == 768
    for capability in ((8, 0), (9, 0), (10, 0), (12, 1)):
        assert mu._mxfp4_default_max_rows(capability) == 192


@pytest.fixture
def cold_sm120(monkeypatch):
    """Real capability cache, cleared: a cold torch.compile runs the lookup itself."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (12, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mg, "mxfp4_grouped_mm_available", lambda device = None: True)
    monkeypatch.setattr(mu, "is_rocm_torch", lambda torch_module = None: False)
    for name in (
        "UNSLOTH_MXFP4_FUSED_GEMM", "UNSLOTH_MXFP4_FUSED_MAX_ROWS", "UNSLOTH_MOE_GROUPED_TRITON",
        "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(mu, "_TRITON_GROUPED_MM_CAPABILITY", {})
    monkeypatch.setattr(mu, "_TRITON_GROUPED_MM_POLICY", {})
    torch._dynamo.reset()
    yield types.SimpleNamespace(device = torch.device("cuda", 0), shape = (E, 64, 2, 16))
    torch._dynamo.reset()


_SAME_FRAME = """
import types, torch
import unsloth_zoo.mxfp4_gemm as mg
import unsloth_zoo.temporary_patches.moe_utils as mu
torch.cuda.get_device_capability = lambda index = None: (12, 0)
torch.cuda.current_device = lambda: 0
mu.is_rocm_torch = lambda torch_module = None: False
mg.mxfp4_grouped_mm_available = lambda device = None: True
param = types.SimpleNamespace(device = torch.device("cuda", 0), shape = (32, 64, 2, 16))

@torch.compiler.disable
def probe():
    return True

def step(x):
    y = x + 1
    use_fused = mu._mxfp4_fused_enabled(param, torch.bfloat16, 768 * 32)
    limit = mu._triton_grouped_mm_max_rows(0, "lora")
    probe()
    return y * (2 if use_fused else 3) + limit

x = torch.randn(4)
got = torch.compile(step)(x)
assert torch.equal(got, step(x))
print("OK")
"""


def test_cold_compile_with_lora_limit_same_frame():
    # Cutoff lookup and Triton LoRA row limit in one frame, then a graph break (forward_native_grouped_mm). Fresh
    # interpreter: the capability cache must be cold and nothing else compiled first.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    for name in (
        "UNSLOTH_MXFP4_FUSED_GEMM", "UNSLOTH_MXFP4_FUSED_MAX_ROWS", "UNSLOTH_MOE_GROUPED_TRITON",
        "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", "UNSLOTH_COMPILE_DISABLE",
    ):
        env.pop(name, None)
    result = subprocess.run([sys.executable, "-c", _SAME_FRAME], env = env, capture_output = True, text = True, timeout = 600)
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-3000:]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("rows", [256, 768])
def test_cold_compile_does_not_recompile(cold_sm120, rows, dynamic):
    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    def step(x):
        return x * 2 if mu._mxfp4_fused_enabled(cold_sm120, torch.bfloat16, rows * E) else x * 3

    compiled = torch.compile(step, backend = backend, fullgraph = True, dynamic = dynamic)
    x = torch.randn(4)
    assert torch.equal(compiled(x), x * (2 if rows < 768 else 3))
    assert torch.equal(compiled(x), x * (2 if rows < 768 else 3))
    assert len(frames) == 1


def test_unindexed_device_uses_current_device(cold_sm120):
    assert mu._mxfp4_fused_max_rows(torch.device("cuda")) == mu._mxfp4_fused_max_rows(torch.device("cuda", 0)) == 768
