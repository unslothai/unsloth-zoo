# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Auto cutoff for the fused MXFP4 expert GEMM: 768 rows per expert on sm_120, 384 on GeForce RTX 40, 320 on GeForce RTX 30 desktop cards, 192 elsewhere (no GPU needed)."""

import os
import subprocess
import sys
import types

import pytest
import torch
import torch.utils.checkpoint

import unsloth_zoo.memory_budget as mb
import unsloth_zoo.mxfp4_gemm as mg
import unsloth_zoo.temporary_patches.moe_utils as mu

E = 32


@pytest.fixture
def arch(monkeypatch):
    def make(capability, rocm = False, name = ""):
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device = None: name)
        monkeypatch.setattr(mg, "mxfp4_grouped_mm_available", lambda device = None: True)
        monkeypatch.setattr(mu, "_triton_grouped_mm_capability", lambda index: tuple(capability))
        monkeypatch.setattr(mu, "is_rocm_torch", lambda torch_module = None: rocm)
        monkeypatch.delenv("UNSLOTH_MXFP4_FUSED_GEMM", raising = False)
        monkeypatch.delenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", raising = False)
        monkeypatch.setattr(mu, "_MXFP4_SHORT_OF_MEMORY", set())
        monkeypatch.setattr(mb, "cuda_reusable_bytes", lambda index = None: (1 << 40, 1 << 40))
        return types.SimpleNamespace(device = torch.device("cuda", 0), shape = torch.Size((E, 64, 2, 16)))
    return make


def fused(param, rows_per_expert):
    return mu._mxfp4_fused_enabled(param, torch.bfloat16, rows_per_expert * E)


@pytest.mark.parametrize("rows", [1, 128, 191, 192, 256, 512, 767])
def test_sm120_fuses_below_768(arch, rows):
    assert fused(arch((12, 0)), rows)


@pytest.mark.parametrize("rows", [768, 1024, 4096])
def test_sm120_dequantizes_from_768(arch, rows):
    assert not fused(arch((12, 0)), rows)


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0), (12, 1)])
def test_other_archs_keep_192(arch, capability):
    param = arch(capability)
    assert fused(param, 191)
    assert not fused(param, 192)
    assert not fused(param, 512)


@pytest.mark.parametrize("rows, want", [(128, True), (192, True), (320, True), (383, True), (384, False), (1024, False)])
@pytest.mark.parametrize("name", ["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4060 Laptop GPU"])
def test_rtx40_fuses_below_384(arch, rows, want, name):
    assert fused(arch((8, 9), name = name), rows) is want


def test_the_tensor_core_kernel_has_a_limit_of_its_own(arch, monkeypatch):
    param = arch((8, 6))
    param.data = None
    monkeypatch.setattr(mg, "_cuda_experts_shape", lambda x, codes, transpose_b: None if transpose_b else (0, 0))
    rows = 512 * E
    assert [mu._mxfp4_fused_enabled(param, torch.bfloat16, rows, (None, t)) for t in (True, False)] == [False, True]
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "dequant")
    assert not mu._mxfp4_fused_enabled(param, torch.bfloat16, rows, (None, False))


@pytest.mark.parametrize("rows, want", [(191, True), (192, True), (256, True), (319, True), (320, False), (1024, False)])
@pytest.mark.parametrize("name", ["NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3060"])
def test_rtx30_fuses_below_320(arch, rows, want, name):
    assert fused(arch((8, 6), name = name), rows) is want


@pytest.mark.parametrize("name", [
    "NVIDIA RTX A6000", "NVIDIA RTX A4000", "NVIDIA A10G", "NVIDIA GeForce RTX 3060 Laptop GPU", "NVIDIA GeForce RTX 3080 Ti Laptop GPU",
])
def test_other_sm86_cards_keep_192(arch, name):
    param = arch((8, 6), name = name)
    assert fused(param, 191)
    assert not fused(param, 192)
    assert not fused(param, 319)


def test_rtx30_switches_win(arch, monkeypatch):
    param = arch((8, 6), name = "NVIDIA GeForce RTX 3060")
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", "192")
    assert fused(param, 191) and not fused(param, 192)
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", "1024")
    assert fused(param, 1023) and not fused(param, 1024)
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "1")
    assert fused(param, 4096)
    for mode in ("0", "dequant"):
        monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", mode)
        assert not fused(param, 1)


def _run_chain(monkeypatch, counts, checkpoint, layers = 3):
    """Outputs, gradients and kernel calls of up / down products in `layers` layers. The kernel is a CPU stand-in."""
    from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
    cuda, calls = torch.device("cuda", 0), []
    gen = torch.Generator().manual_seed(0)
    counts = torch.tensor(counts, dtype = torch.int32)
    offsets, owner = counts.cumsum(0).to(torch.int32), torch.repeat_interleave(torch.arange(len(counts)), counts)

    def kernel(x, blocks, scales, counts, transpose_b = True, addend = None):
        calls.append(transpose_b)
        weight = mxfp4_dequantize_torch(blocks, scales.cpu_scales, dtype = x.dtype)
        weight = weight.transpose(-2, -1) if transpose_b else weight
        out = x.new_zeros(x.shape[0], weight.shape[2])
        for e in owner.unique().tolist():
            out = out.index_add(0, (owner == e).nonzero()[:, 0], x[owner == e] @ weight[e])
        return out if addend is None else out + addend

    monkeypatch.setattr(mg, "mxfp4_expert_grouped_mm", kernel)
    params = []
    for _ in range(layers):
        blocks = torch.randint(0, 256, (len(counts), 32, 1, 16), dtype = torch.uint8, generator = gen)
        scales = torch.randint(118, 124, (len(counts), 32, 1), dtype = torch.uint8, generator = gen)
        params.append(types.SimpleNamespace(
            device = cuda, shape = blocks.shape, data = blocks, mxfp4_scales = types.SimpleNamespace(device = cuda, cpu_scales = scales),
        ))

    def layer(x, param):
        for transpose_b in (True, False):
            def provider(transpose = transpose_b):
                return mxfp4_dequantize_torch(param.data, param.mxfp4_scales.cpu_scales, transpose = transpose)
            param.dequantize = lambda dtype, token_counts = None, transpose = None: provider(transpose)
            x = mu._mxfp4_base_grouped_mm(x, offsets, counts, provider, True, (param, transpose_b))
        return x / x.detach().abs().amax().clamp_min(1e-6)

    start = x = torch.randn(len(owner), 32, generator = gen).to(torch.bfloat16).requires_grad_()
    for param in params:
        x = torch.utils.checkpoint.checkpoint(layer, x, param, use_reentrant = False) if checkpoint else layer(x, param)
    x.float().square().sum().backward()
    return x.detach().float(), start.grad.float(), len(calls)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("counts", [[256] * 2, [765, 0, 2]], ids = ["even", "one_expert_takes_all"])
def test_rtx30_runs_the_kernel_in_every_layer(arch, monkeypatch, counts, checkpoint):
    arch((8, 6), name = "NVIDIA GeForce RTX 3060")
    out, grad, calls = _run_chain(monkeypatch, counts, checkpoint)
    assert calls == (12 if checkpoint else 6)
    arch((8, 6), name = "NVIDIA GeForce RTX 3060 Laptop GPU")
    want, want_grad, calls = _run_chain(monkeypatch, counts, checkpoint)
    assert calls == 0
    for got, ref in ((out, want), (grad, want_grad)):
        assert ref.abs().max() > 0
        torch.testing.assert_close(got, ref, rtol = 2e-2, atol = 2e-2 * ref.abs().max().item())


@pytest.mark.parametrize("name", ["NVIDIA L4", "NVIDIA L40S", "NVIDIA RTX 4000 Ada Generation", "NVIDIA RTX 6000 Ada Generation"])
def test_other_sm89_cards_keep_192(arch, name):
    param = arch((8, 9), name = name)
    assert fused(param, 191)
    assert not fused(param, 192)
    assert not fused(param, 320)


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


# Fakes CUDA, Triton and the probe, never the lookups under test; keep the probe eager (traced, it breaks the graph).
_FAKE_SM120 = """
import types, torch
import unsloth_zoo.mxfp4_gemm as mg
import unsloth_zoo.temporary_patches.moe_utils as mu
STATE = {"device": 0, "probes": 0}
CAPABILITY = {0: (12, 0), 1: (9, 0)}


def capability(index = None):
    index = getattr(index, "index", index)
    return CAPABILITY[STATE["device"] if index is None else index]

def eager_probe(device):
    STATE["probes"] += 1
    t = torch.randn(4, generator = torch.Generator(device = "cpu").manual_seed(0))
    return bool(torch.allclose(t, t, atol = float(t.abs().max().item())))

# CUDA present only as mxfp4_gemm sees it: a global torch.cuda.is_available() makes dynamo save the CUDA RNG state.
fake_cuda = types.SimpleNamespace(**vars(torch.cuda))
fake_cuda.is_available = lambda: True
fake_cuda.current_device = lambda: STATE["device"]
fake_cuda.get_device_capability = capability
fake_torch = types.SimpleNamespace(**vars(torch))
fake_torch.cuda = fake_cuda
fake_torch.autocast = lambda device_type, enabled = True: torch.autocast("cpu", enabled = enabled)

for module, name, value in (
    (mg, "torch", fake_torch),
    (torch.cuda, "get_device_capability", capability),
    (torch.cuda, "current_device", lambda: STATE["device"]),
    (mu, "is_rocm_torch", lambda torch_module = None: False),
    (mg, "is_rocm_torch", lambda torch_module = None: False),
    (mg, "_HAS_TRITON", True),
    (mg, "_triton_too_old", lambda: False),
    (mg, "_triton_lowers_dot", lambda capability, version: True),
    (mg, "_probe", eager_probe),
    (mg, "_AVAILABLE", {}),
    (mu, "_TRITON_GROUPED_MM_CAPABILITY", {}),
    (mu, "_TRITON_GROUPED_MM_POLICY", {}),
):
    PATCH(module, name, value)
"""

_ENV = (
    "UNSLOTH_MXFP4_FUSED_GEMM", "UNSLOTH_MXFP4_FUSED_MAX_ROWS", "UNSLOTH_MOE_GROUPED_TRITON",
    "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS",
)


@pytest.fixture
def cold_sm120(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising = False)
    scope = {"PATCH": monkeypatch.setattr}
    exec(_FAKE_SM120, scope)
    torch._dynamo.reset()
    yield types.SimpleNamespace(
        param = types.SimpleNamespace(device = torch.device("cuda", 0), shape = (E, 64, 2, 16)), state = scope["STATE"],
    )
    torch._dynamo.reset()


_SAME_FRAME = _FAKE_SM120.replace("    PATCH(module, name, value)", "    setattr(module, name, value)") + """
import sys
rows = int(sys.argv[1])
param = types.SimpleNamespace(device = torch.device("cuda", 0), shape = (32, 64, 2, 16))

@torch.compiler.disable
def probe():
    return True

def step(x):
    y = x + 1
    use_fused = mu._mxfp4_fused_enabled(param, torch.bfloat16, rows * 32)
    limit = mu._triton_grouped_mm_max_rows(0, "lora")
    probe()
    return y * (2 if use_fused else 3) + limit

frames = []

def backend(gm, example_inputs):
    frames.append(gm)
    return gm.forward

x = torch.randn(4)
compiled = torch.compile(step, backend = backend)
got = compiled(x)
first = len(frames)
assert first == 2, f"{first} frames: only probe() may break the graph, the lookups must not"
assert torch.equal(compiled(x), got)
assert len(frames) == first, f"recompiled on call 2: {first} -> {len(frames)} frames"
assert torch.equal(got, step(x))
print("OK")
"""


@pytest.mark.parametrize("rows", [256, 768])
def test_cold_compile_with_lora_limit_same_frame(rows):
    # Fresh interpreter so the module-level caches start cold.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    for name in _ENV + ("UNSLOTH_COMPILE_DISABLE",):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-c", _SAME_FRAME, str(rows)], env = env, cwd = root, capture_output = True, text = True,
        timeout = 600,
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-3000:]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("rows", [256, 768])
def test_cold_compile_does_not_recompile(cold_sm120, rows, dynamic):
    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    def step(x):
        return x * 2 if mu._mxfp4_fused_enabled(cold_sm120.param, torch.bfloat16, rows * E) else x * 3

    compiled = torch.compile(step, backend = backend, fullgraph = True, dynamic = dynamic)
    x = torch.randn(4)
    assert torch.equal(compiled(x), x * (2 if rows < 768 else 3))
    assert torch.equal(compiled(x), x * (2 if rows < 768 else 3))
    assert len(frames) == 1
    assert cold_sm120.state["probes"] == (1 if rows < 768 else 0)


def test_unindexed_device_uses_current_device(cold_sm120):
    assert mu._mxfp4_fused_max_rows(torch.device("cuda")) == mu._mxfp4_fused_max_rows(torch.device("cuda", 0)) == 768
    cold_sm120.state["device"] = 1
    assert mu._mxfp4_fused_max_rows(torch.device("cuda")) == 192


def test_unindexed_device_switch_recompiles(cold_sm120):
    compiled = torch.compile(lambda t: t + mu._mxfp4_fused_max_rows(torch.device("cuda")), fullgraph = True)
    x = torch.zeros(1)
    assert compiled(x).item() == 768
    cold_sm120.state["device"] = 1
    assert compiled(x).item() == 192


@pytest.mark.parametrize("device", ["cpu", "meta", "mps"])
def test_non_cuda_device_keeps_192_without_cuda(monkeypatch, device):
    monkeypatch.delenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", raising = False)
    monkeypatch.setattr(mu, "is_rocm_torch", lambda torch_module = None: False)

    def no_cuda(*args, **kwargs):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "current_device", no_cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", no_cuda)
    assert mu._mxfp4_fused_max_rows(torch.device(device)) == 192


def test_packed_when_unpacked_experts_do_not_fit(arch, monkeypatch):
    param = arch((8, 6), name = "NVIDIA GeForce RTX 3060")
    need = 2 * E * 64 * 64
    free = [int(1.5 * need)]
    monkeypatch.setattr(mb, "cuda_reusable_bytes", lambda index = None: (free[0], 1 << 40))
    assert fused(param, 319) and not fused(param, 320)
    free[0] -= 1
    assert fused(param, 320)
    free[0] = 1 << 40   # the plan that left no room stays
    assert fused(param, 320)
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "dequant")
    assert not fused(param, 320)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_memory_runs_short_between_two_layers(arch, monkeypatch, checkpoint):
    arch((8, 6), name = "NVIDIA GeForce RTX 3060")
    asked = []

    def reusable(index = None):
        asked.append(index)
        return (1 << 40 if len(asked) < 4 else 0), 1 << 40

    monkeypatch.setattr(mb, "cuda_reusable_bytes", reusable)
    out, grad, calls = _run_chain(monkeypatch, [400, 400], checkpoint)
    assert len(asked) == 4 and calls > 0
    arch((8, 6), name = "NVIDIA GeForce RTX 3060")
    want, want_grad, calls = _run_chain(monkeypatch, [400, 400], checkpoint)
    assert calls == 0
    for got, ref in ((out, want), (grad, want_grad)):
        torch.testing.assert_close(got, ref, rtol = 2e-2, atol = 2e-2 * ref.abs().max().item())
