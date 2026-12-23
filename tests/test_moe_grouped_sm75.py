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

"""fp16 grouped GEMMs on T4 / RTX 20 GPUs run as one tensor-core launch (moe_grouped_sm75), with the loop's results."""

import pytest
import torch
import torch.utils.checkpoint

from unsloth_zoo.temporary_patches import moe_grouped_sm75 as SG
from unsloth_zoo.temporary_patches import moe_utils as MU

SM75 = torch.cuda.is_available() and torch.version.cuda is not None and torch.cuda.get_device_capability(0) == (7, 5)
gpu = pytest.mark.skipif(not SM75, reason = "needs a T4 or RTX 20 GPU")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in ("UNSLOTH_MOE_SM75_GROUPED", "UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_DISABLE_MOE_TRITON",
                 "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", "UNSLOTH_GPTOSS_FP16_GEMM"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(SG, "_OFF_REASON", None)
    torch._dynamo.reset()   # compiled code bakes the switches in


# ---- CPU: routing, fallbacks, tile arithmetic, source ----

def _card(monkeypatch, name = "Tesla T4", cap = (7, 5)):
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cap)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: name)
    monkeypatch.setattr(torch.cuda, "_compile_kernel", lambda *a, **k: None, raising = False)
    monkeypatch.setattr(SG, "_DEVICE_OK", {})
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {})
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_POLICY", {})
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_OP", object())


@pytest.mark.parametrize("name, cap, on", [
    ("Tesla T4", (7, 5), True), ("NVIDIA GeForce RTX 2080 Ti", (7, 5), True), ("Quadro RTX 6000", (7, 5), True),
    ("NVIDIA T4G", (7, 5), True), ("NVIDIA GeForce GTX 1660 Ti", (7, 5), False), ("NVIDIA T400", (7, 5), False),
    ("NVIDIA T1000", (7, 5), False), ("Tesla V100-SXM2-16GB", (7, 0), False), ("NVIDIA GeForce RTX 3060", (8, 6), False),
])
def test_only_sm75_cards_with_tensor_cores(monkeypatch, name, cap, on):
    _card(monkeypatch, name, cap)
    assert SG.sm75_on(0) is on
    assert MU._sm75_grouped_on(0) is on


def test_kill_switch(monkeypatch):
    _card(monkeypatch)
    for off in ("0", "false", "off"):
        monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", off)
        assert not SG.sm75_on(0)
    monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", "1")
    assert SG.sm75_on(0)


def test_torch_without_kernel_compiler_says_so_once(monkeypatch, capsys):
    _card(monkeypatch)
    monkeypatch.delattr(torch.cuda, "_compile_kernel")
    assert not SG.sm75_on(0) and not SG.sm75_on(0)
    said = capsys.readouterr().out
    assert said.count("Unsloth:") == 1 and "newer torch" in said


class _Operand:
    def __init__(self, shape, dtype = torch.float16):
        self.shape, self.dtype, self.device = shape, dtype, torch.device("cuda", 0)

    def dim(self):
        return len(self.shape)


@pytest.mark.parametrize("E, K, N, rows, takes", [
    (128, 2048, 16, 8, True), (128, 16, 768, 256, True), (64, 2048, 16, 500, True), (32, 2880, 64, 128, True),
    (64, 2048, 1024, 8, False), (32, 2880, 2880, 1024, False),   # expert weights: cuBLAS per expert is faster
    (8, 4096, 16, 64, False), (32, 2880, 16, 1024, False),       # few experts, many values per expert
])
def test_routing_policy(monkeypatch, E, K, N, rows, takes):
    _card(monkeypatch)
    monkeypatch.setattr(MU, "_PLAIN_TENSOR_TYPES", (_Operand,))
    monkeypatch.setenv("UNSLOTH_DISABLE_MOE_TRITON", "1")   # Triton's switch does not turn the CUDA kernel off
    x, w = _Operand((E * rows, K)), _Operand((E, K, N))
    assert MU._triton_grouped_mm_wanted(x, w) is takes
    monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", "force")
    assert MU._triton_grouped_mm_wanted(x, w)
    monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", "0")
    assert not MU._triton_grouped_mm_wanted(x, w)
    monkeypatch.delenv("UNSLOTH_MOE_SM75_GROUPED")
    assert not MU._sm75_grouped_mm_on(_Operand((E * rows, K), torch.bfloat16))


def test_traced_expert_weights_keep_mains_op(monkeypatch):
    _card(monkeypatch)
    monkeypatch.setattr(MU, "_PLAIN_TENSOR_TYPES", (_Operand,))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_class_on", lambda *a: False)
    assert MU._triton_grouped_mm_wanted(_Operand((4096, 2048)), _Operand((64, 2048, 16)))
    assert not MU._triton_grouped_mm_wanted(_Operand((4096, 2048)), _Operand((64, 2048, 1024)))
    assert not MU._triton_grouped_mm_wanted(_Operand((4096, 2048)), _Operand((8, 2048, 16)))


@pytest.mark.parametrize("mode", ["default", "force"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_compiled_routing_with_a_stand_in_launch(monkeypatch, mode, dynamic):
    """Policy, custom op, autograd and torch.compile for real, the kernel replaced by the loop: rows on both sides of the
    size limit and an expert-sized weight in one compiled function."""
    launches = []
    monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", mode)
    monkeypatch.setattr(SG, "_MAX_VALUES_PER_EXPERT", 100 * (256 + 16))
    monkeypatch.setattr(SG, "sm75_mm_or_none", lambda x, w, ends: launches.append(1) or _loop(x, w, ends))
    monkeypatch.setattr(MU, "_sm75_grouped_mm_on", lambda t: t.dtype == torch.float16)
    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: False)
    monkeypatch.setattr(MU, "_triton_grouped_mm_wanted", lambda x, w: MU._sm75_takes(x, *w.shape))
    def f(x, a, w, ends):
        return MU._grouped_mm_with_backward_fix(x, a, ends).sum(1) + MU._grouped_mm_with_backward_fix(x, w, ends).sum(1)
    compiled = torch.compile(f, fullgraph = True, dynamic = dynamic, backend = "aot_eager")
    a, w = torch.randn(16, 256, 16, dtype = torch.float16), torch.randn(16, 256, 160, dtype = torch.float16)
    for rows in (32, 120):
        ends, x0 = torch.arange(1, 17, dtype = torch.int32) * rows, torch.randn(16 * rows, 256, dtype = torch.float16)
        got = []
        for fn in (f, compiled):
            launches.clear()
            x = x0.clone().requires_grad_()
            y = fn(x, a, w, ends)
            y.float().square().mean().backward()
            assert len(launches) == (4 if mode == "force" else 2 if rows == 32 else 0)
            got.append((y.detach(), x.grad))
        assert all(torch.allclose(p.float(), q.float(), rtol = 1e-2, atol = 1e-2) for p, q in zip(*got))


def test_declined_call_in_a_capture_never_reads_the_host(monkeypatch):
    _card(monkeypatch)
    monkeypatch.setattr(MU, "_triton_grouped_mm_rows_ok", lambda *a: False)
    for capturing in (False, True):
        monkeypatch.setattr(MU, "_cuda_capturing", lambda device: capturing)
        assert MU._sm75_loops(torch.device("cuda", 0), 4096, 64, 2048, 16) is not capturing


def _loop(x, w, ends):
    out, start = x.new_zeros(x.shape[0], w.shape[-1]), 0
    for e, end in enumerate(ends.tolist()):
        out[start:end] = x[start:end] @ w[e]
        start = end
    return out


@pytest.mark.parametrize("err", [OSError("CUDA_HOME environment variable is not set"), RuntimeError("CUDA error")])
def test_failed_kernel_keeps_the_previous_path_and_says_why_once(monkeypatch, capsys, err):
    def fail(*a, **k):
        raise err
    monkeypatch.setattr(MU, "_sm75_grouped_mm_on", lambda t: SG._OFF_REASON is None)
    monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", "force")
    monkeypatch.setattr(SG, "_CHECKED", {None: True})
    monkeypatch.setattr(SG, "_launch", fail)
    before = SG.SM75_CALLS["fallback"]
    x, w = torch.randn(20, 24, dtype = torch.float16), torch.randn(3, 40, 24, dtype = torch.float16).transpose(-2, -1)
    ends = torch.tensor([7, 7, 18], dtype = torch.int32)
    for _ in range(2):
        y = MU._grouped_mm_triton_op_impl(x, w, ends)
        # that path leaves the rows past the last end unwritten
        assert y.shape == (20, 40) and torch.allclose(y[:18].float(), _loop(x, w, ends)[:18].float(), atol = 1e-2)
    said = capsys.readouterr().out
    assert said.count("Unsloth: the fast MoE expert kernel") == 1 and str(err) in said
    assert SG.SM75_CALLS["fallback"] == before + 1


def test_out_of_memory_is_not_a_reason_to_turn_off(monkeypatch):
    def oom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(SG, "_CHECKED", {None: True})
    with pytest.raises(torch.cuda.OutOfMemoryError):
        SG._guarded(oom, torch.device("cpu"))
    assert SG._OFF_REASON is None


def test_self_check_ignores_the_default_device(monkeypatch):
    monkeypatch.setattr(SG, "sm75_grouped_mm", lambda x, w, ends: _loop(x.double(), w.double(), ends))
    def wgrad(x, g, ends):
        starts = [0, *ends.tolist()]
        return torch.stack([x[a:b].double().T @ g[a:b].double() for a, b in zip(starts, starts[1:])])
    monkeypatch.setattr(SG, "sm75_grouped_wgrad", wgrad)
    with torch.device("meta"):   # as torch.set_default_device("cuda") does, without a GPU
        SG._self_check(torch.device("cpu"))


def test_compile_needs_no_cuda_toolkit(monkeypatch):
    from torch.utils import cpp_extension
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", None)
    seen = []
    monkeypatch.setattr(torch.cuda, "_compile_kernel", lambda *a, **k: seen.append(cpp_extension.CUDA_HOME), raising = False)
    SG._compile("", "k")
    assert seen[0] is not None and cpp_extension.CUDA_HOME is None


@pytest.mark.parametrize("seed", range(6))
def test_row_ends_place_every_tile_once(seed):
    """The kernel's block -> (expert, rows) map, over every block of the grid: each row once, no expert mixed."""
    g = torch.Generator().manual_seed(seed)
    BM, E = (32, 64, 128)[seed % 3], 12
    counts = [int(c) for c in torch.randint(0, 5, (E,), generator = g) ** 4]
    ends = torch.tensor(counts).cumsum(0).tolist()
    start = lambda e: min(ends[e - 1], M) if e else 0
    for M in (ends[-1] + 37, ends[-1]):
        seen = [0] * M
        for at in range(M // BM + E + 1):
            e = max(i for i in range(E + 1) if start(i) // BM + i <= at)
            stop = start(e + 1) if e < E else M
            r0 = start(e) + (at - (start(e) // BM + e)) * BM
            for r in range(r0, min(stop, r0 + BM)):
                seen[r] += 1
        assert seen == [1] * M


def test_sources_compile_for_sm75():
    from torch.utils import cpp_extension
    try:
        from torch.cuda import _utils
        _utils._get_gpu_rtc_library()
    except (ImportError, AttributeError, OSError):
        pytest.skip("reason: this torch build ships no NVRTC (CPU wheel or torch < 2.8)")
    home = cpp_extension.CUDA_HOME
    cpp_extension.CUDA_HOME = home or "/"
    try:
        for K, N in ((2048, 768), (2048, 16), (16, 2048)):
            for source, name in ((SG.gemm_source(SG.gemm_config(512, 8, K, N), True, True), "sm75_gemm"),
                                 (SG.wgrad_source(SG.wgrad_config(512, 8, K, N), True), "sm75_wgrad")):
                assert "mma.sync.aligned.m16n8k8" in source
                assert len(_utils._nvrtc_compile(source, name, "75")[0]) > 1000
    finally:
        cpp_extension.CUDA_HOME = home


# ---- GPU ----

@pytest.fixture
def _force(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", "force")


force = pytest.mark.usefixtures("_force")

def _ends(counts, device = "cuda"):
    return torch.tensor(counts, dtype = torch.int32, device = device).cumsum(0).to(torch.int32)


COUNTS = {"even": [64] * 8, "empty_and_one": [0, 1, 130, 0, 0, 7, 1, 0], "skewed": [2000, 3, 0, 1, 5, 0, 64, 65], "none": [0] * 8}


def _rel(y, ref):
    return ((y.double() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


@gpu
@force
@pytest.mark.parametrize("routing", COUNTS)
@pytest.mark.parametrize("K, N", [(256, 128), (512, 16), (16, 512), (250, 131), (37, 300), (64, 4), (5, 48)])
@pytest.mark.parametrize("transposed", [True, False])
@pytest.mark.parametrize("rest", [0, 9])
def test_forward_backward_parity_with_fp64(routing, K, N, transposed, rest):
    torch.manual_seed(0)
    ends, E = _ends(COUNTS[routing]), 8
    M = int(ends[-1]) + rest
    base = torch.randn(E, *((N, K) if transposed else (K, N)), device = "cuda", dtype = torch.float16, requires_grad = True)
    w = base.transpose(-2, -1) if transposed else base
    x = torch.randn(M, K, device = "cuda", dtype = torch.float16, requires_grad = True)
    g = torch.randn(M, N, device = "cuda", dtype = torch.float16) * 0.1
    calls = dict(SG.SM75_CALLS)
    y = MU._grouped_mm_with_backward_fix(x, w, ends)
    y.backward(g)
    assert not M or SG.SM75_CALLS["gemm"] == calls["gemm"] + 2
    assert SG.SM75_CALLS["fallback"] == calls["fallback"]
    rows = int(ends[-1])
    ref = _loop(x.detach().double(), w.detach().double(), ends)
    refx = _loop(g.double(), w.detach().double().transpose(-2, -1), ends)
    refw, loopw, start = torch.zeros(E, K, N, device = "cuda", dtype = torch.float64), torch.zeros(E, K, N, device = "cuda"), 0
    for e, end in enumerate(ends.tolist()):
        refw[e] = x[start:end].detach().double().T @ g[start:end].double()
        loopw[e] = x[start:end].detach().T @ g[start:end]
        start = end
    gw = base.grad.transpose(-2, -1) if transposed else base.grad
    for got, want, loop in (
        (y.detach(), ref, _loop(x.detach(), w.detach(), ends)),
        (x.grad, refx, _loop(g, w.detach().transpose(-2, -1), ends)),
        (gw, refw, loopw),
    ):
        assert got.dtype == torch.float16 and got.shape == want.shape
        assert _rel(got, want) <= 1.05 * _rel(loop, want) + 1e-7
    assert not y[rows:].any() and not x.grad[rows:].any()


@gpu
@force
def test_fp16_overflow_matches_the_loop():
    # Partial sums pass 65504 and come back: fp32 accumulation keeps them finite; a total above it is inf as in the loop.
    x = torch.full((40, 64), 200.0, device = "cuda", dtype = torch.float16)
    w = torch.full((2, 64, 32), 100.0, device = "cuda", dtype = torch.float16)
    w[0, 32:] = -100.0
    ends = _ends([17, 23])
    y = MU._grouped_mm_with_backward_fix(x, w, ends)
    assert torch.equal(y, _loop(x, w, ends)) and not y[:17].any() and y[17:].isinf().all()


@gpu
@force
def test_no_host_read_and_kill_switch(monkeypatch):
    x, w, ends = torch.randn(512, 256, device = "cuda", dtype = torch.float16), \
        torch.randn(8, 256, 128, device = "cuda", dtype = torch.float16), _ends(COUNTS["even"])
    MU._grouped_mm_with_backward_fix(x, w, ends)
    before, syncs = SG.SM75_CALLS["gemm"], sum(MU.grouped_mm_sync_calls().values())
    torch.cuda.set_sync_debug_mode("error")
    try:
        y = MU._grouped_mm_with_backward_fix(x, w, ends)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert SG.SM75_CALLS["gemm"] == before + 1 and sum(MU.grouped_mm_sync_calls().values()) == syncs
    monkeypatch.setenv("UNSLOTH_MOE_SM75_GROUPED", "0")
    loop = MU._grouped_mm_with_backward_fix(x, w, ends)
    assert SG.SM75_CALLS["gemm"] == before + 1
    assert torch.allclose(y.float(), loop.float(), atol = 0.1)


@gpu
@force
def test_torch_compile_forward_and_backward():
    def f(x, w, ends):
        return MU._grouped_mm_with_backward_fix(x, w, ends) * 2
    compiled = torch.compile(f, fullgraph = True)
    for counts in (COUNTS["even"], COUNTS["skewed"]):
        ends = _ends(counts)
        outs = []
        w0 = torch.randn(8, 128, 256, device = "cuda", dtype = torch.float16)
        x0 = torch.randn(int(ends[-1]), 256, device = "cuda", dtype = torch.float16)
        for fn in (f, compiled):
            x, w = x0.clone().requires_grad_(), w0.clone().requires_grad_()
            before = SG.SM75_CALLS["gemm"]
            y = fn(x, w.transpose(-2, -1), ends)
            y.float().square().mean().backward()
            assert SG.SM75_CALLS["gemm"] == before + 2
            outs.append((y.detach(), x.grad, w.grad))
        assert all(torch.equal(a, b) for a, b in zip(*outs))


@gpu
def test_torch_compile_with_the_default_policy():
    """One compiled function, rows on both sides of the size limit and an expert-sized weight: eager and compiled each stay
    within fp16 error of fp64. They are not compared value by value: sums that cancel to near 0 differ with the fp16 rounding order."""
    def f(x, a, w, ends):
        return MU._grouped_mm_with_backward_fix(x, a, ends).sum(1) + MU._grouped_mm_with_backward_fix(x, w, ends).sum(1)
    compiled = torch.compile(f, fullgraph = True, dynamic = True)
    a, w = torch.randn(16, 512, 16, device = "cuda", dtype = torch.float16), torch.randn(16, 512, 256, device = "cuda", dtype = torch.float16)
    launches, errors = [], {}
    for rows in (32, 2500):
        ends, x0 = _ends([rows] * 16), torch.randn(16 * rows, 512, device = "cuda", dtype = torch.float16)
        ref = x0.double().requires_grad_()
        want = _loop(ref, a.double(), ends).sum(1) + _loop(ref, w.double(), ends).sum(1)
        want.square().mean().backward()
        for name, fn in (("eager", f), ("compiled", compiled)):
            x, before = x0.clone().requires_grad_(), SG.SM75_CALLS["gemm"]
            y = fn(x, a, w, ends)
            y.float().square().mean().backward()
            errors[rows, name, "out"], errors[rows, name, "grad"] = _rel(y.detach(), want.detach()), _rel(x.grad, ref.grad)
            launches.append(SG.SM75_CALLS["gemm"] - before)
    assert max(errors.values()) < 1e-3, errors
    assert launches == [2, 2, 0, 0]


@gpu
@force
def test_gradient_checkpointing():
    x0, w, ends = torch.randn(512, 256, device = "cuda", dtype = torch.float16), \
        torch.randn(8, 128, 256, device = "cuda", dtype = torch.float16, requires_grad = True), _ends(COUNTS["even"])
    grads = []
    for reentrant in (None, True, False):
        x = x0.clone().requires_grad_()
        run = lambda t: MU._grouped_mm_with_backward_fix(t, w.transpose(-2, -1), ends)
        y = run(x) if reentrant is None else torch.utils.checkpoint.checkpoint(run, x, use_reentrant = reentrant)
        grads.append(torch.autograd.grad(y.float().square().mean(), x)[0] if reentrant is not True else
                     (y.float().square().mean().backward(), x.grad)[1])
    assert torch.equal(grads[0], grads[1]) and torch.equal(grads[0], grads[2])


@gpu
@force
def test_cuda_graph_capture():
    x, w, ends = torch.randn(512, 256, device = "cuda", dtype = torch.float16), \
        torch.randn(8, 256, 128, device = "cuda", dtype = torch.float16), _ends(COUNTS["even"])
    want = MU._grouped_mm_with_backward_fix(x, w, ends)
    assert not MU.grouped_mm_backend_reads_host_offsets(x, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = MU._grouped_mm_with_backward_fix(x, w, ends)
    graph.replay()
    assert torch.equal(y, want)
    # A kernel that is not loaded yet is not loaded inside a capture: the call declines.
    odd = torch.randn(512, 250, device = "cuda", dtype = torch.float16)
    SG._KERNELS.clear()
    before = SG.SM75_CALLS["fallback"]
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        assert SG.sm75_mm_or_none(odd, w[:, :250].contiguous(), ends) is None
    assert SG.SM75_CALLS["fallback"] == before + 1 and SG._OFF_REASON is None


@gpu
@force
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs two GPUs")
def test_second_gpu_while_the_first_is_current():
    torch.cuda.set_device(0)
    x = torch.randn(512, 256, device = "cuda:1", dtype = torch.float16, requires_grad = True)
    w, ends = torch.randn(8, 256, 128, device = "cuda:1", dtype = torch.float16), _ends(COUNTS["even"], "cuda:1")
    before = SG.SM75_CALLS["gemm"]
    y = MU._grouped_mm_with_backward_fix(x, w, ends)
    y.float().square().sum().backward()
    assert SG.SM75_CALLS["gemm"] == before + 2 and SG._OFF_REASON is None and torch.cuda.current_device() == 0
    assert _rel(y.detach(), _loop(x.detach().double(), w.double(), ends)) < 1e-3
