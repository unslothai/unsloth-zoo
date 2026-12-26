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

"""Generic MoE Triton grouped GEMM. Auto declines on sm90 / sm100, so kernel tests force UNSLOTH_MOE_GROUPED_TRITON=1."""

import logging

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG
from unsloth_zoo.temporary_patches import moe_utils as MU
from unsloth_zoo.rocm_build import is_rocm_torch

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason = "needs CUDA")
needs_kernel = pytest.mark.skipif(
    not CUDA or MG.triton is None or MU._GROUPED_MM_TRITON_OP is None,
    reason = "needs CUDA, Triton and torch.library.custom_op",
)
nvidia_policy = pytest.mark.skipif(
    is_rocm_torch(torch), reason = "asserts the NVIDIA arch tables, which ROCm does not read",
)
_ENV = ("UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS")


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising = False)
    saved_cap = dict(MU._TRITON_GROUPED_MM_CAPABILITY)
    MU._TRITON_GROUPED_MM_POLICY.clear()
    yield
    MU._TRITON_GROUPED_MM_CAPABILITY.clear()
    MU._TRITON_GROUPED_MM_CAPABILITY.update(saved_cap)
    MU._TRITON_GROUPED_MM_POLICY.clear()


def _skip_unless_forcing_engages():
    # For base-sized GEMMs UNSLOTH_MOE_GROUPED_TRITON=1 is a no-op below sm80 by design (_triton_grouped_mm_policy,
    # test_gate_table): T4 keeps torch._grouped_mm there; only LoRA GEMMs take Triton on sm75.
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("forcing the Triton grouped GEMM is off below sm80 by design")


def _force_on(monkeypatch, max_rows = None):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    if max_rows is not None:
        monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", str(max_rows))


def _mock_cap(cap, index = 0):
    MU._TRITON_GROUPED_MM_CAPABILITY[index] = cap
    MU._TRITON_GROUPED_MM_POLICY.clear()


def _problem(counts, K, N, dtype, transposed = True, seed = 0, device = "cuda"):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    counts = torch.tensor(counts, dtype = torch.int64)
    E, M = counts.numel(), int(counts.sum())
    x = torch.randn(M, K, generator = g).to(device, dtype)
    if transposed:   # [E, N, K] parameter seen as an [E, K, N] view, as the MoE path passes it
        param = (torch.randn(E, N, K, generator = g) * 0.1).to(device, dtype)
    else:
        param = (torch.randn(E, K, N, generator = g) * 0.1).to(device, dtype)
    dy = torch.randn(M, N, generator = g).to(device, dtype)
    offs = counts.cumsum(0).to(device = device, dtype = torch.int32)
    return x, param, dy, offs, counts


def _weight(param, transposed):
    return param.transpose(-2, -1) if transposed else param


def _run(fn, x, param, dy, offs, transposed):
    x = x.detach().clone().requires_grad_(True)
    p = param.detach().clone().requires_grad_(True)
    y = fn(x, _weight(p, transposed), offs)
    y.backward(dy)
    return y.detach(), x.grad.detach(), p.grad.detach()


def _fp64(x, param, dy, counts, transposed):
    w = param.double()
    w = w.transpose(-2, -1) if transposed else w        # [E, K, N]
    e_of = torch.repeat_interleave(torch.arange(counts.numel()), counts).to(x.device)
    we = w[e_of]
    y = torch.einsum("mk,mkn->mn", x.double(), we)
    dx = torch.einsum("mn,mkn->mk", dy.double(), we)
    dw = torch.zeros_like(w)
    for e in range(counts.numel()):
        rows = e_of == e
        dw[e] = x.double()[rows].T @ dy.double()[rows]
    if transposed:
        dw = dw.transpose(-2, -1)
    return y, dx, dw


def _rel(a, ref):
    return ((a.double() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def _calls():
    return dict(MG.GENERIC_CALLS)




_KINDS = ("lora", "many", "mid", "few", "dw", "dw_few")
_AUTO = {
    (8, 0): {"lora": -1, "many": 2048, "mid": 4096, "few": 512, "dw": 128, "dw_few": 128},
    (12, 0): {"lora": -1, "many": 2048, "mid": 1024, "few": 256, "dw": 256, "dw_few": 64},
    (12, 1): {"lora": -1, "many": 2048, "mid": 256, "few": 256, "dw": 64, "dw_few": 64},
    (8, 9): {"lora": -1, "many": 1024, "mid": 2048, "few": 32, "dw": 0, "dw_few": 0},
    (8, 6): {"lora": -1, "many": 2048, "mid": 2048, "few": 32, "dw": 0, "dw_few": 0},
    (7, 5): {"lora": 128, "many": 0, "mid": 0, "few": 0, "dw": 0, "dw_few": 0},
}


@pytest.mark.parametrize("cap", [(7, 5), (8, 0), (8, 6), (8, 7), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)])
@pytest.mark.parametrize("kind", _KINDS)
def test_gate_table(monkeypatch, cap, kind):
    # Use is_rocm_torch, not torch.version.hip: some ROCm wheels leave hip unset.
    if MG.triton is None or MU._GROUPED_MM_TRITON_OP is None or is_rocm_torch(torch):
        pytest.skip("gate is off without Triton / custom_op / on HIP")
    _mock_cap(cap)
    auto = _AUTO.get(cap, {}).get(kind, 0)
    forced = -1 if cap >= (8, 0) or (cap >= (7, 5) and kind == "lora") else 0
    assert MU._triton_grouped_mm_max_rows(0, kind) == auto
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "auto")
    assert MU._triton_grouped_mm_max_rows(0, kind) == auto
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert MU._triton_grouped_mm_max_rows(0, kind) == forced
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", "64")
    assert MU._triton_grouped_mm_max_rows(0, kind) == (64 if forced else 0)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "auto")
    assert MU._triton_grouped_mm_max_rows(0, kind) == (64 if auto else 0)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    assert MU._triton_grouped_mm_max_rows(0, kind) == 0
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    monkeypatch.setenv("UNSLOTH_DISABLE_MOE_TRITON", "1")
    assert MU._triton_grouped_mm_max_rows(0, kind) == 0


def test_gate_kind():
    assert MU._triton_grouped_mm_kind(2048, 16, 128) == "lora"     # LoRA A
    assert MU._triton_grouped_mm_kind(16, 1536, 128) == "lora"     # LoRA B
    assert MU._triton_grouped_mm_kind(2048, 1536, 128) == "many"   # Qwen3 gate_up
    assert MU._triton_grouped_mm_kind(2048, 1536, 64) == "many"
    assert MU._triton_grouped_mm_kind(4096, 28672, 8) == "few"
    assert MU._triton_grouped_mm_kind(5120, 16384, 16) == "few"
    assert MU._triton_grouped_mm_kind(14336, 4096, 8) == "few"
    assert MU._triton_grouped_mm_kind(4096, 12800, 16) == "few"
    assert MU._triton_grouped_mm_kind(6400, 4096, 16) == "few"
    assert MU._triton_grouped_mm_kind(4096, 6144, 32) == "few"     # exactly 24 << 20
    assert MU._triton_grouped_mm_kind(4096, 6143, 32) == "mid"
    assert MU._triton_grouped_mm_kind(1536, 1024, 40) == "mid"
    assert MU._triton_grouped_mm_kind(2880, 5760, 32) == "mid"
    assert MU._triton_grouped_mm_kind(2048, 2816, 60) == "mid"
    assert MU._triton_grouped_mm_kind(64, 2048, 128) == "many"     # LoRA r=64: base limits


@needs_kernel
@nvidia_policy
@pytest.mark.parametrize("rows_per_expert, triton_dw", [(100, True), (200, False)])
def test_base_dw_above_limit_uses_torch(rows_per_expert, triton_dw):
    """Base dW above the "dw" limit falls back to torch._grouped_mm; forward and dX stay on Triton."""
    if MU._GROUPED_MM_TRITON_OP is None or MG.triton is None or not MU._check_torch_grouped_mm_supported():
        pytest.skip("no custom_op / Triton / torch._grouped_mm")
    index = torch.cuda.current_device()
    _mock_cap((8, 0), index)                                     # few: 512 rows, dw: 128 rows
    E, K, N = 4, 64, 96
    x, param, dy, offs, counts = _problem([rows_per_expert] * E, K, N, torch.bfloat16)
    before = _calls()
    y, dx, dw = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, True)
    after = _calls()
    assert after["gemm"] - before["gemm"] == 2                   # forward + dX on Triton
    assert after["wgrad"] - before["wgrad"] == (1 if triton_dw else 0)
    ref_y, ref_dx, ref_dw = _fp64(x, param, dy, counts, True)
    assert _rel(y, ref_y) < 1e-2 and _rel(dx, ref_dx) < 1e-2 and _rel(dw, ref_dw) < 1e-2


@needs_kernel
@nvidia_policy
@pytest.mark.parametrize("cap, E, rows_per_expert, triton_dw", [
    ((12, 0), 64, 256, True), ((12, 0), 64, 257, False),       # RTX PRO 6000, >= 64 experts: "dw" 256
    ((12, 0), 4, 64, True), ((12, 0), 4, 65, False),           # < 64 experts: "dw_few" stays 64
    ((12, 1), 64, 64, True), ((12, 1), 64, 65, False),         # GB10 keeps 64 (not remeasured)
    ((8, 0), 64, 128, True), ((8, 0), 4, 129, False),          # A100 unchanged: 128 for both
])
def test_base_dw_limit_per_arch(cap, E, rows_per_expert, triton_dw):
    """Base dW takes Triton up to the "dw" (>= 64 experts) / "dw_few" limit; forward + dX stay on Triton."""
    if MU._GROUPED_MM_TRITON_OP is None or MG.triton is None or not MU._check_torch_grouped_mm_supported():
        pytest.skip("no custom_op / Triton / torch._grouped_mm")
    index = torch.cuda.current_device()
    _mock_cap(cap, index)
    K, N = 64, 96
    x, param, dy, offs, counts = _problem([rows_per_expert] * E, K, N, torch.bfloat16)
    before = _calls()
    y, dx, dw = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, True)
    after = _calls()
    assert after["gemm"] - before["gemm"] == 2
    assert after["wgrad"] - before["wgrad"] == (1 if triton_dw else 0)
    ref_y, ref_dx, ref_dw = _fp64(x, param, dy, counts, True)
    assert _rel(y, ref_y) < 1e-2 and _rel(dx, ref_dx) < 1e-2 and _rel(dw, ref_dw) < 1e-2


def test_gate_off_on_hip(monkeypatch):
    """HIP outside the ROCm table: auto keeps the loop; an explicit UNSLOTH_MOE_GROUPED_TRITON=1 is honoured."""
    if MG.triton is None or MU._GROUPED_MM_TRITON_OP is None:
        pytest.skip("gate is off without Triton / custom_op")
    _mock_cap((8, 0))
    monkeypatch.setattr(torch.version, "hip", "6.4", raising = False)
    MU._TRITON_GROUPED_MM_POLICY.clear()
    assert MU._triton_grouped_mm_max_rows(0) == 0
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert MU._triton_grouped_mm_max_rows(0) == -1


@needs_kernel
@nvidia_policy
def test_gate_rows_threshold_and_operands(monkeypatch):
    if MU._GROUPED_MM_TRITON_OP is None or MG.triton is None:
        pytest.skip("no custom_op / Triton")
    index = torch.cuda.current_device()
    _mock_cap((8, 0), index)
    E, K, N = 4, 40, 48                                          # "mid": min(K, N) > 32 (not LoRA), E < 64 (not many)
    w = torch.empty(E, N, K, device = "cuda", dtype = torch.bfloat16).transpose(-2, -1)
    at = lambda m, dtype = torch.bfloat16, weight = w: MU._triton_grouped_mm_wanted(
        torch.empty(m, weight.shape[1], device = "cuda", dtype = dtype), weight)
    assert at(4096 * E) and not at(4096 * E + 1)
    # stride-0 expand: one 6144 x 4096 slice backs all E experts.
    big = torch.empty(1, 6144, 4096, device = "cuda", dtype = torch.bfloat16).expand(E, 6144, 4096).transpose(-2, -1)
    assert at(512 * E, weight = big) and not at(512 * E + 1, weight = big)
    many = torch.empty(64, 40, 48, device = "cuda", dtype = torch.bfloat16)
    assert at(2048 * 64, weight = many) and not at(2048 * 64 + 1, weight = many)
    lora = torch.empty(E, 40, 16, device = "cuda", dtype = torch.bfloat16)
    assert at(100000 * E, weight = lora)                          # LoRA class: no row limit
    _mock_cap((8, 9), index)
    assert at(2048 * E) and not at(2048 * E + 1)
    assert at(32 * E, weight = big) and not at(32 * E + 1, weight = big)
    assert at(1024 * 64, weight = many) and not at(1024 * 64 + 1, weight = many)
    assert at(100000 * E, weight = lora)
    _mock_cap((8, 6), index)
    assert at(2048 * E) and not at(2048 * E + 1)
    assert at(32 * E, weight = big) and not at(32 * E + 1, weight = big)
    assert at(2048 * 64, weight = many) and not at(2048 * 64 + 1, weight = many)
    assert at(100000 * E, weight = lora)
    _mock_cap((7, 5), index)                                      # T4: LoRA only, rows counted at rank 16
    assert not at(1) and not at(1, weight = many)
    assert at(128 * E, weight = lora) and not at(128 * E + 1, weight = lora)
    lora8 = torch.empty(E, 40, 8, device = "cuda", dtype = torch.bfloat16)
    assert at(128 * E, weight = lora8) and not at(128 * E + 1, weight = lora8)
    lora32 = torch.empty(E, 40, 32, device = "cuda", dtype = torch.bfloat16)
    assert at(64 * E, weight = lora32) and not at(64 * E + 1, weight = lora32)
    lora32_b = torch.empty(E, 32, 48, device = "cuda", dtype = torch.bfloat16)   # LoRA B: K is the rank
    assert at(64 * E, weight = lora32_b) and not at(64 * E + 1, weight = lora32_b)
    _mock_cap((9, 0), index)
    assert not at(1)
    _mock_cap((8, 0), index)
    assert not at(8, torch.float32, w.float())                  # fp32
    assert not at(8, torch.float16)                             # mixed dtypes
    assert at(8, torch.float16, w.half())
    assert not MU._triton_grouped_mm_wanted(torch.empty(8, K, dtype = torch.bfloat16), w.cpu())  # CPU
    assert not MU._triton_grouped_mm_wanted(torch.empty(2, 8, K, device = "cuda", dtype = torch.bfloat16), w)
    assert not at(8, torch.bfloat16, torch.empty(0, K, N, device = "cuda", dtype = torch.bfloat16))  # no experts
    class _Sub(torch.Tensor):
        pass
    assert not at(8, torch.bfloat16, w.as_subclass(_Sub))           # tensor subclass (DTensor, float8, ...)
    assert at(8, torch.bfloat16, torch.nn.Parameter(w.detach().contiguous(), requires_grad = False))
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", "16")
    assert at(16 * E) and not at(16 * E + 1)
    assert at(16 * E, weight = lora) and not at(16 * E + 1, weight = lora)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    assert not at(1)



@needs_kernel
@nvidia_policy
def test_t4_lora_on_triton_at_training_rows(monkeypatch):
    if MU._GROUPED_MM_TRITON_OP is None or MG.triton is None:
        pytest.skip("no custom_op / Triton")
    index = torch.cuda.current_device()
    E, rows = 64, 1024 * 8
    lora_a = torch.empty(E, 2048, 16, device = "cuda", dtype = torch.float16)
    lora_b = torch.empty(E, 16, 2048, device = "cuda", dtype = torch.float16)
    base = torch.empty(E, 2048, 1024, device = "cuda", dtype = torch.float16)
    at = lambda m, weight: MU._triton_grouped_mm_wanted(
        torch.empty(m, weight.shape[1], device = "cuda", dtype = torch.float16), weight)
    _mock_cap((7, 5), index)
    assert at(rows, lora_a) and at(rows, lora_b) and not at(rows, base)
    assert not at(2 * rows, lora_a) and not at(2 * rows, lora_b)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    assert not at(rows, lora_a) and not at(rows, lora_b)
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_TRITON")
    for cap, base_rows in (((8, 0), 2048), ((8, 9), 1024)):
        _mock_cap(cap, index)
        assert at(rows, lora_a) and at(rows, lora_b)
        assert at(base_rows * E, base) and not at(base_rows * E + 1, base)


def test_t4_policy_table_raises_only_lora():
    table = MU._TRITON_GROUPED_MM_AUTO_ROWS
    assert table[(7, 5)] == {"lora": 128, "many": 0, "mid": 0, "few": 0, "dw": 0, "dw_few": 0}
    assert table[(8, 0)] == {"lora": -1, "many": 2048, "mid": 4096, "few": 512, "dw": 128, "dw_few": 128}
    assert table[(8, 9)] == {"lora": -1, "many": 1024, "mid": 2048, "few": 32, "dw": 0, "dw_few": 0}



_CASES = {
    "empty_skewed": ([0, 1, 37, 0, 200, 3, 0, 15], 64, 96),
    "odd_dims": ([5, 0, 19, 7], 72, 40),
    "odd_nk": ([9, 33, 0, 2], 33, 17),
    "lora_A_r1": ([12, 0, 40, 7], 64, 1),
    "lora_A_r7": ([12, 0, 40, 7], 64, 7),
    "lora_A_r8": ([12, 0, 40, 7], 64, 8),
    "lora_A_r16": ([12, 0, 40, 7], 64, 16),
    "lora_A_r64": ([12, 0, 40, 7], 64, 64),
    "lora_B_r1": ([12, 0, 40, 7], 1, 96),
    "lora_B_r7": ([12, 0, 40, 7], 7, 96),
    "lora_B_r16": ([12, 0, 40, 7], 16, 96),
    "lora_B_r64": ([12, 0, 40, 7], 64, 96),
    "many_experts": ([3, 0, 1, 2] * 32, 128, 64),
}


def _per_expert_matmul(x, w, offs):
    outs, start = [], 0
    for e, end in enumerate(offs.tolist()):
        outs.append(x[start:end] @ w[e])
        start = end
    return torch.cat(outs)


def _torch_reference(monkeypatch, x, param, dy, offs, transposed):
    """The main-branch path; its backward rejects unaligned rows (LoRA rank 1 / 7), so compare a per-expert matmul."""
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    before = _calls()
    try:
        out = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, transposed)
    except RuntimeError as exc:
        if "16 bytes" not in str(exc):
            raise
        out = _run(_per_expert_matmul, x, param, dy, offs, transposed)
    assert _calls() == before
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    return out


@needs_kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("transposed", [True, False])
@pytest.mark.parametrize("case", list(_CASES))
def test_matches_fp64_at_least_as_well_as_torch(monkeypatch, dtype, transposed, case):
    _skip_unless_forcing_engages()
    counts, K, N = _CASES[case]
    x, param, dy, offs, counts_t = _problem(counts, K, N, dtype, transposed)
    ref = _fp64(x, param, dy, counts_t, transposed)
    base = _torch_reference(monkeypatch, x, param, dy, offs, transposed)
    _force_on(monkeypatch)
    before = _calls()
    got = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, transposed)
    after = _calls()
    assert after["gemm"] - before["gemm"] == 2 and after["wgrad"] - before["wgrad"] == 1, (before, after)
    for name, g, b, r in zip(("out", "dX", "dW"), got, base, ref):
        assert g.shape == r.shape and g.dtype == dtype, name
        assert torch.isfinite(g).all(), name
        eg, eb = _rel(g, r), _rel(b, r)
        # same fp32 accumulation, one rounding to dtype: at most torch's error (5% slack for summation order)
        assert eg <= eb * 1.05 + 1e-7, (name, eg, eb)


@needs_kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_zero_rows(monkeypatch, dtype):
    _force_on(monkeypatch)
    x, param, dy, offs, _ = _problem([0, 0, 0], 32, 48, dtype)
    y, dx, dw = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, True)
    assert y.shape == (0, 48) and dx.shape == (0, 32)
    assert dw.shape == param.shape and (dw == 0).all()


@needs_kernel
def test_rows_past_last_offset_are_ignored(monkeypatch):
    """Rows past offs[-1] stay unwritten, as torch._grouped_mm, and never feed the output or dW."""
    _force_on(monkeypatch)
    x, param, dy, offs, counts = _problem([6, 0, 11], 40, 24, torch.bfloat16)
    M = x.shape[0]
    tail = 5
    x_pad = torch.cat([x, torch.full((tail, x.shape[1]), float("nan"), device = "cuda", dtype = x.dtype)])
    dy_pad = torch.cat([dy, torch.full((tail, dy.shape[1]), float("nan"), device = "cuda", dtype = dy.dtype)])
    y, dx, dw = _run(MU._grouped_mm_with_backward_fix, x_pad, param, dy_pad, offs, True)
    y0, dx0, dw0 = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, True)
    assert torch.equal(y[:M], y0) and torch.equal(dx[:M], dx0) and torch.equal(dw, dw0)


@needs_kernel
def test_engagement_counter_and_modulelist(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_grouped_modulelist as ML
    # K, N > 32: a base-sized GEMM (min(K, N) <= 32 is the LoRA class, which forcing does take on sm75).
    x, param, dy, offs, _ = _problem([4, 9, 0, 3], 48, 64, torch.bfloat16)
    # Declined path is torch._grouped_mm: absent on torch 2.7, refuses or crashes on some ROCm cards, so gate it on the probe.
    if MU._triton_grouped_mm_max_rows(torch.cuda.current_device()) == 0 and MU._check_torch_grouped_mm_supported():
        before = _calls()
        ML._grouped_mm_fix(x, param.transpose(-2, -1), offs)
        MU._grouped_mm_with_backward_fix(x, param.transpose(-2, -1), offs)
        assert _calls() == before
    _force_on(monkeypatch)
    before = _calls()
    y_ml = ML._grouped_mm_fix(x, param.transpose(-2, -1), offs)
    y_mu = MU._grouped_mm_with_backward_fix(x, param.transpose(-2, -1), offs)
    after = _calls()
    if torch.cuda.get_device_capability() < (8, 0):
        # forcing declines base-sized GEMMs below sm80 (K, N > 32 here): both entry points stay on torch
        assert after == before
    else:
        assert after["gemm"] - before["gemm"] == 2 and after["fallback"] == before["fallback"]
    assert torch.equal(y_ml, y_mu)


@needs_kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_eager_twin_is_bitwise_the_custom_op(monkeypatch, dtype):
    """Eager calls take the autograd.Function twin (no custom-op dispatch cost), traced calls the op."""
    _force_on(monkeypatch)
    x, param, dy, offs, _ = _problem([12, 0, 40, 7, 1], 64, 96, dtype)
    twin = _run(MU._triton_grouped_mm, x, param, dy, offs, True)
    op = _run(MU._GROUPED_MM_TRITON_OP, x, param, dy, offs, True)
    for a, b in zip(twin, op):
        assert torch.equal(a, b)


@needs_kernel
@pytest.mark.parametrize("backend", ["triton", "cublas"])
def test_ends_matches_counts(backend):
    """grouped_gemm / grouped_wgrad(ends = True) read cumulative ends like rows per expert."""
    x, param, dy, offs, counts = _problem([12, 0, 40, 7, 1], 64, 96, torch.bfloat16)
    c = counts.to("cuda", torch.int32)
    w = param.transpose(-2, -1)
    a = MG.grouped_gemm(x, w, c, x.dtype, b_trans = False, backend = backend)
    b = MG.grouped_gemm(x, w, offs, x.dtype, b_trans = False, backend = backend, ends = True)
    assert torch.equal(a, b)
    a = MG.grouped_wgrad(x, dy, c, x.dtype, num_experts = 5, backend = backend)
    b = MG.grouped_wgrad(x, dy, offs, x.dtype, num_experts = 5, backend = backend, ends = True)
    assert torch.equal(a, b)




def _main_branch(inputs, weight, offsets):
    # _grouped_mm_with_backward_fix before the Triton branch (zoo main 3e6a7be3).
    if (
        inputs.dtype == torch.float16 and weight.dtype == torch.float16
        and MU._GROUPED_MM_FP16_OP is not None and torch.compiler.is_compiling()
    ):
        return MU._GROUPED_MM_FP16_OP(inputs, weight, offsets)
    return MU._grouped_mm_eager(inputs, weight, offsets)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["kill_switch", "disable_triton", "sm90_auto", "sm100_auto", "sm80_above_rows"])
def test_declined_path_is_bitwise_main(monkeypatch, dtype, mode):
    if not MU._check_torch_grouped_mm_supported():
        pytest.skip("torch._grouped_mm unsupported here")
    index = torch.cuda.current_device()
    counts = [40, 0, 70, 30]
    if mode == "kill_switch":
        monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    elif mode == "disable_triton":
        monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
        monkeypatch.setenv("UNSLOTH_DISABLE_MOE_TRITON", "1")
    elif mode == "sm90_auto":
        _mock_cap((9, 0), index)
    elif mode == "sm100_auto":
        _mock_cap((10, 0), index)
    else:
        _mock_cap((8, 0), index)
        monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", "16")   # 140 rows > 16 * 4
    x, param, dy, offs, _ = _problem(counts, 64, 96, dtype)
    assert not MU._triton_grouped_mm_wanted(x, param.transpose(-2, -1))
    before = _calls()
    head = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, True)
    main = _run(_main_branch, x, param, dy, offs, True)
    assert _calls() == before
    for a, b in zip(head, main):
        assert torch.equal(a, b)


def test_declined_branch_is_the_main_code():
    """Everything after the Triton branch is the main-branch body, unchanged."""
    import inspect
    src = inspect.getsource(MU._grouped_mm_with_backward_fix)
    body = src.split('"""')[-1]
    assert body.strip().startswith(
        "if _triton_grouped_mm_wanted(inputs, weight):\n        return _triton_grouped_mm(inputs, weight, offsets)"
    )
    main_body = inspect.getsource(_main_branch).split("zoo main 3e6a7be3).")[-1]
    norm = lambda s: " ".join(s.replace("MU.", "").split())
    assert norm(main_body) in norm(body)




@needs_kernel
def test_self_check_failure_falls_back_to_torch(monkeypatch, caplog):
    _skip_unless_forcing_engages()
    if not MU._check_torch_grouped_mm_supported():
        pytest.skip("torch._grouped_mm unsupported here")
    _force_on(monkeypatch)
    monkeypatch.setattr(MG, "_GENERIC_SELF_CHECKED", {})
    monkeypatch.setattr(MG, "_GENERIC_DISABLED_REASON", None)

    def broken(device):
        raise RuntimeError("simulated miscompile")

    monkeypatch.setattr(MG, "_self_check_generic", broken)
    x, param, dy, offs, _ = _problem([5, 0, 19, 7], 64, 96, torch.bfloat16)
    before = _calls()
    with caplog.at_level(logging.WARNING):
        y, dx, dw = _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, True)
        _run(MU._grouped_mm_with_backward_fix, x, param, dy, offs, True)
    after = _calls()
    assert after["gemm"] == before["gemm"] and after["wgrad"] == before["wgrad"]
    assert after["fallback"] - before["fallback"] == 6     # fwd, dX, dW twice
    assert sum("failed its self-check" in r.getMessage() for r in caplog.records) == 1
    assert "simulated miscompile" in MG._GENERIC_DISABLED_REASON
    y_ref = MU._grouped_mm_eager(x, param.transpose(-2, -1), offs)
    assert torch.equal(y, y_ref)


@needs_kernel
def test_self_check_oom_propagates(monkeypatch):
    _skip_unless_forcing_engages()
    _force_on(monkeypatch)
    monkeypatch.setattr(MG, "_GENERIC_SELF_CHECKED", {})
    monkeypatch.setattr(MG, "_GENERIC_DISABLED_REASON", None)

    def oom(device):
        raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(MG, "_self_check_generic", oom)
    x, param, dy, offs, _ = _problem([5, 0, 19, 7], 64, 96, torch.bfloat16)
    with pytest.raises(torch.OutOfMemoryError):
        MU._grouped_mm_with_backward_fix(x, param.transpose(-2, -1), offs)
    assert MG._GENERIC_DISABLED_REASON is None


@needs_kernel
def test_real_self_check_passes():
    MG._self_check_generic(torch.device("cuda", torch.cuda.current_device()))
    assert MG.triton_grouped_available(torch.device("cuda", torch.cuda.current_device()))




@needs_kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_opcheck(dtype):
    if not hasattr(torch.library, "opcheck"):
        pytest.skip("torch.library.opcheck missing")
    x, param, dy, offs, _ = _problem([5, 0, 19, 7], 64, 96, dtype)
    w = param.detach().clone().requires_grad_(True)
    torch.library.opcheck(torch.ops.unsloth_zoo.grouped_mm_triton.default,
                          (x.clone().requires_grad_(True), w.transpose(-2, -1), offs))
    torch.library.opcheck(torch.ops.unsloth_zoo.grouped_mm_triton.default,
                          (x, param.transpose(-2, -1).contiguous(), offs))
    torch.library.opcheck(torch.ops.unsloth_zoo.grouped_mm_triton_wgrad.default, (x, dy, offs))


@needs_kernel
@pytest.mark.parametrize("transposed", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_eager_dw_fallback_with_broadcast_grad(dtype, transposed):
    # sm89's auto table hands every base dW (K, N > 32) to the torch._grouped_mm fallback; the grad of y.sum() arrives
    # as a stride-0 expand, and dW must still match fp64 (test_opcheck saw it differ under AOT).
    if not MU._grouped_mm_supported_on(torch.device("cuda", torch.cuda.current_device())):
        pytest.skip("torch._grouped_mm unsupported here")
    _mock_cap((8, 9), torch.cuda.current_device())
    x, param, _, offs, counts = _problem([5, 0, 19, 7], 64, 96, dtype, transposed = transposed)
    ref_dy = torch.ones(x.shape[0], _weight(param, transposed).shape[-1], device = "cuda", dtype = dtype)
    _, ref_dx, ref_dw = _fp64(x, param, ref_dy, counts, transposed)
    _, size_dx, size_dw = _fp64(x.abs(), param.abs(), ref_dy, counts, transposed)
    for fn in (MU._triton_grouped_mm, torch.ops.unsloth_zoo.grouped_mm_triton.default):
        xx = x.detach().clone().requires_grad_(True)
        p = param.detach().clone().requires_grad_(True)
        before = _calls()
        fn(xx, _weight(p, transposed), offs).sum().backward()
        assert _calls()["wgrad"] == before["wgrad"]            # dW took the torch fallback, not the Triton kernel
        # torch may round each 8-row partial sum to the output dtype (RTX 4090 bf16), so bound by the sum of |terms|, not
        # |ref|, which can cancel: eps is two roundings.
        rtol = torch.finfo(dtype).eps
        for got, ref, size in ((p.grad, ref_dw, size_dw), (xx.grad, ref_dx, size_dx)):
            bad = (got.double() - ref).abs() > rtol * size + 1e-4 * ref.abs().max()
            assert not bad.any(), (fn, bad.nonzero()[:4].tolist(), (got.double() - ref).abs().max().item())


def _lora_block(x, base, lora_a, lora_b, offs):
    # frozen base through a transposed view + a LoRA pair, as forward_native_grouped_mm runs them
    y = MU._grouped_mm_with_backward_fix(x, base.transpose(-2, -1), offs)
    h = MU._grouped_mm_with_backward_fix(x, lora_a, offs)
    return y + 2.0 * MU._grouped_mm_with_backward_fix(h, lora_b, offs)


def _lora_case(M_counts, dtype, seed = 0):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    E, K, N, R = len(M_counts), 64, 96, 16
    counts = torch.tensor(M_counts)
    x = torch.randn(int(counts.sum()), K, generator = g).to("cuda", dtype)
    base = (torch.randn(E, N, K, generator = g) * 0.1).to("cuda", dtype)
    a = (torch.randn(E, K, R, generator = g) * 0.1).to("cuda", dtype)
    b = (torch.randn(E, R, N, generator = g) * 0.1).to("cuda", dtype)
    offs = counts.cumsum(0).to("cuda", torch.int32)
    return x, base, a, b, offs


def _lora_run(fn, case):
    x, base, a, b, offs = case
    x = x.clone().requires_grad_(True)
    a = a.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    y = fn(x, base, a, b, offs)
    (y.float().square().sum()).backward()
    return y.detach(), x.grad, a.grad, b.grad


@needs_kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_compile_fullgraph_matches_eager(monkeypatch, dtype):
    _skip_unless_forcing_engages()
    _force_on(monkeypatch)
    torch._dynamo.reset()
    case = _lora_case([30, 0, 50, 20], dtype)
    eager = _lora_run(_lora_block, case)
    before = _calls()
    compiled_fn = torch.compile(_lora_block, fullgraph = True)
    compiled = _lora_run(compiled_fn, case)
    after = _calls()
    assert after["gemm"] - before["gemm"] == 6 and after["wgrad"] - before["wgrad"] == 2, (before, after)
    for name, e, c in zip(("out", "dX", "dA", "dB"), eager, compiled):
        assert torch.isfinite(c).all(), name
        # the GEMMs are opaque and deterministic; only the inductor glue (y + 2 * delta) may round differently
        assert torch.allclose(e.float(), c.float(), rtol = 2e-2, atol = 2e-2), name
    for name, e, c in zip(("dA", "dB"), eager[2:], compiled[2:]):
        assert torch.equal(e, c) or torch.allclose(e.float(), c.float(), rtol = 1e-2, atol = 1e-2), name


@needs_kernel
def test_compile_ops_bitwise_eager(monkeypatch):
    """The op alone, compiled: output and grads bitwise the eager op's."""
    _force_on(monkeypatch)
    torch._dynamo.reset()
    x, param, dy, offs, _ = _problem([30, 0, 50, 20], 64, 96, torch.bfloat16)
    fn = lambda x, w, offs: MU._grouped_mm_with_backward_fix(x, w, offs)
    eager = _run(fn, x, param, dy, offs, True)
    compiled = _run(torch.compile(fn, fullgraph = True), x, param, dy, offs, True)
    for e, c in zip(eager, compiled):
        assert torch.equal(e, c)


@needs_kernel
def test_compile_never_recompiles_across_threshold(monkeypatch, request):
    _skip_unless_forcing_engages()
    if not MU._check_torch_grouped_mm_supported():
        pytest.skip("torch._grouped_mm unsupported here")
    from torch._dynamo.testing import CompileCounterWithBackend
    _force_on(monkeypatch, max_rows = 16)     # E = 4: Triton up to 64 rows
    # No FX graph cache: an older checkout's identical graph would reload its M guards.
    import torch._inductor.config as inductor_config
    no_cache = inductor_config.patch(fx_graph_cache = False)   # the config's own patch: setattr / delattr breaks it
    no_cache.__enter__()
    request.addfinalizer(lambda: no_cache.__exit__(None, None, None))
    # Eager first, above and below the cutoff: the one-time grouped_mm probes then never flip a global under the trace.
    for counts in ([8, 0, 20, 12], [40, 0, 50, 20]):
        _lora_run(_lora_block, _lora_case(counts, torch.bfloat16))
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled_fn = torch.compile(_lora_block, fullgraph = True, dynamic = True, backend = counter)
    seen = []
    for counts in ([8, 0, 20, 12], [10, 5, 20, 12], [16, 16, 16, 16], [40, 0, 50, 20], [60, 10, 50, 30], [9, 3, 7, 11]):
        case = _lora_case(counts, torch.bfloat16)
        before = _calls()
        out = _lora_run(compiled_fn, case)
        engaged = _calls()["gemm"] > before["gemm"]   # before the eager reference, which launches too
        ref = _lora_run(_lora_block, case)
        seen.append((sum(counts), engaged))
        assert engaged == (sum(counts) <= 64), seen
        assert torch.allclose(out[0].float(), ref[0].float(), rtol = 2e-2, atol = 2e-2)
    from torch._dynamo.utils import guard_failures
    assert counter.frame_count == 1, (counter.frame_count, seen, {k.co_name: v for k, v in guard_failures.items()})


@needs_kernel
def test_compile_kill_switch_never_reaches_kernel(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    if not MU._check_torch_grouped_mm_supported():
        pytest.skip("torch._grouped_mm unsupported here")
    torch._dynamo.reset()
    case = _lora_case([30, 0, 50, 20], torch.bfloat16)
    before = _calls()
    _lora_run(torch.compile(_lora_block, fullgraph = True), case)
    assert _calls() == before




def _transformers_moe():
    try:
        import transformers.integrations.moe as tm
    except Exception:
        return None
    return tm if hasattr(tm, "_grouped_mm") else None


@needs_kernel
def test_transformers_grouped_mm_wrapper(monkeypatch):
    _skip_unless_forcing_engages()
    tm = _transformers_moe()
    if tm is None:
        pytest.skip("transformers without integrations.moe._grouped_mm")
    from unsloth_zoo.temporary_patches import moe_experts_interface as MEI
    MEI._patch_transformers_grouped_mm()
    wrapped = tm._grouped_mm
    assert getattr(wrapped, "_unsloth_patched", False)
    MEI._patch_transformers_grouped_mm()
    assert tm._grouped_mm is wrapped                     # idempotent
    original = wrapped._unsloth_original

    x, param, dy, offs, counts = _problem([5, 0, 19, 7], 64, 96, torch.bfloat16)
    # declined (auto on sm90 / sm100, kill switch): the original's output, bitwise
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    before = _calls()
    assert torch.equal(tm._grouped_linear(x, param, offs), original(x, param.transpose(-2, -1), offs))
    assert _calls() == before
    _force_on(monkeypatch)
    got = _run(lambda a, w, o: tm._grouped_linear(a, w.transpose(-2, -1), o, is_transposed = False),
               x, param, dy, offs, True)
    after = _calls()
    assert after["gemm"] - before["gemm"] == 2 and after["wgrad"] - before["wgrad"] == 1
    ref = _fp64(x, param, dy, counts, True)
    for name, g, r in zip(("out", "dX", "dW"), got, ref):
        assert _rel(g, r) < 1e-2, name
    # mixed dtypes (fp32 activations, bf16 experts): the original, which casts
    before = _calls()
    xf = x.float()
    assert torch.equal(tm._grouped_mm(xf, param.transpose(-2, -1), offs), original(xf, param.transpose(-2, -1), offs))
    assert _calls() == before


@needs_kernel
@pytest.mark.parametrize("twin", [True, False])
def test_double_backward_matches_torch(monkeypatch, twin):
    """create_graph=True keeps a graph through the grads (gradient penalties, HVPs), like torch._grouped_mm."""
    if not MU._check_torch_grouped_mm_supported():
        pytest.skip("needs torch._grouped_mm")
    _force_on(monkeypatch)
    x0, param, dy, offs, _ = _problem([12, 0, 40, 7, 1], 64, 96, torch.bfloat16)
    fn = MU._triton_grouped_mm if twin else MU._GROUPED_MM_TRITON_OP

    def second(f):
        x = x0.detach().clone().requires_grad_(True)
        w = param.detach().clone().requires_grad_(True)
        y = f(x, w.transpose(-2, -1), offs)
        gx, gw = torch.autograd.grad((y.float() * dy.float()).sum(), (x, w), create_graph = True)
        assert gx.requires_grad and gw.requires_grad
        (gx.float().square().sum() + gw.float().square().sum()).backward()
        return x.grad.float(), w.grad.float()

    ours = second(fn)
    ref = second(lambda a, b, o: torch._grouped_mm(a, b, offs = o))
    for a, b in zip(ours, ref):
        assert torch.isfinite(a).all() and (a - b).norm() <= 2e-2 * b.norm()


def test_gate_lora_rank_scaling(monkeypatch):
    """CPU-checkable: a positive LoRA limit counts rows at rank 16; wider ranks count r / 16; -1 stays unlimited."""
    dev = torch.device("cuda", 0)
    limits = {}
    monkeypatch.setattr(MU, "_triton_grouped_mm_max_rows", lambda index, kind = "lora": limits[kind])
    limits.update(lora = 64, many = 0, mid = 0, few = 0)
    E = 8
    assert MU._triton_grouped_mm_rows_ok(dev, 64 * E, E, 2048, 16)
    assert not MU._triton_grouped_mm_rows_ok(dev, 64 * E + 1, E, 2048, 16)
    assert MU._triton_grouped_mm_rows_ok(dev, 64 * E, E, 2048, 4)             # below 16 counts as 16
    assert MU._triton_grouped_mm_rows_ok(dev, 32 * E, E, 32, 1536)            # LoRA B, rank 32
    assert not MU._triton_grouped_mm_rows_ok(dev, 32 * E + 1, E, 32, 1536)
    assert not MU._triton_grouped_mm_rows_ok(dev, 1, E, 2048, 1536)           # base GEMM off
    assert not MU._triton_grouped_mm_rows_ok(dev, 482, 8, 2048, 17)          # 482 * 17 / 16 = 512.125: over budget
    assert MU._triton_grouped_mm_rows_ok(dev, 481, 8, 2048, 17)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", "48")        # an explicit limit is not rank-scaled
    assert MU._triton_grouped_mm_rows_ok(dev, 64 * E, E, 2048, 32)
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS")
    limits.update(lora = -1)
    assert MU._triton_grouped_mm_rows_ok(dev, 10 ** 7, E, 2048, 32)


def test_lora_pad_checks_both_gemms(monkeypatch):
    """Rank between in and out dims: LoRA A and B fall in different row budgets; skipping the pad needs both on Triton."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    monkeypatch.setattr(MU, "_triton_grouped_mm_wanted", lambda inputs, weight: True)
    monkeypatch.setattr(mg, "triton_grouped_available", lambda device: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_rows_ok", lambda device, M, E, K, N: min(K, N) <= 16)
    x = torch.empty(256, 16)
    A, B = torch.empty(4, 16, 20), torch.empty(4, 20, 32)
    assert not MU._lora_rank_pad_needed(x, A)
    assert MU._lora_rank_pad_needed(x, A, B)


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("cap", [(11, 5), (9, 4), (11, 0), (12, 0), (12, 1)])
@pytest.mark.parametrize("kind", ["lora", "many", "mid", "few", "dw", "dw_few"])
def test_gate_table_rocm(monkeypatch, platform, cap, kind):
    """ROCm on Linux: auto routes LoRA GEMMs on gfx1151 (11, 5) and every gfx12 card to Triton, many-expert base GEMMs
    (<= 64 rows/expert) on gfx1151 only;
    forcing it on works on any arch and OS, and UNSLOTH_MOE_GROUPED_TRITON=0 / UNSLOTH_DISABLE_MOE_TRITON=1 keep every
    GEMM on torch._grouped_mm."""
    if MG.triton is None or MU._GROUPED_MM_TRITON_OP is None:
        pytest.skip("gate is off without Triton / custom_op")
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *a, **k: True)
    monkeypatch.setattr(MU.sys, "platform", platform)
    _mock_cap(cap)
    auto = 0
    if platform == "linux" and kind == "lora" and (cap == (11, 5) or cap[0] == 12):
        auto = -1
    elif platform == "linux" and kind == "many" and cap == (11, 5):
        auto = 64
    assert MU._triton_grouped_mm_max_rows(0, kind) == auto
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert MU._triton_grouped_mm_max_rows(0, kind) == -1
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    assert MU._triton_grouped_mm_max_rows(0, kind) == 0
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "auto")
    monkeypatch.setenv("UNSLOTH_DISABLE_MOE_TRITON", "1")
    assert MU._triton_grouped_mm_max_rows(0, kind) == 0


def test_the_rocm_gfx12_row_leaves_nvidia_alone(monkeypatch):
    # RTX PRO 6000 and RTX 50 report (12, 0) as an RX 9000 does, and (12, 1) has its own row: both keep NVIDIA's table.
    if MG.triton is None or MU._GROUPED_MM_TRITON_OP is None:
        pytest.skip("gate is off without Triton / custom_op")
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *a, **k: False)
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_TRITON", raising = False)
    monkeypatch.delenv("UNSLOTH_DISABLE_MOE_TRITON", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", raising = False)
    for cap in ((12, 0), (12, 1), (12, 7), (8, 9)):
        MU._TRITON_GROUPED_MM_POLICY.clear()
        _mock_cap(cap)
        for kind in ("lora", "many", "mid", "few", "dw", "dw_few"):
            want = MU._TRITON_GROUPED_MM_AUTO_ROWS.get(cap, {}).get(kind, 0)
            assert MU._triton_grouped_mm_max_rows(0, kind) == want


@pytest.mark.parametrize("mode, flash_next, e128", [("auto", True, False), ("1", True, True), ("0", False, False)])
def test_gfx1151_many_row_cap(monkeypatch, mode, flash_next, e128):
    """Linux gfx1151 auto: Qwen3.8-Flash-Next (E 512, 40 rows/expert) base GEMMs take Triton, E 128 at 256 rows/expert
    (Triton fwd 0.66-0.75x the loop) stays on the loop; =1 routes both, =0 neither."""
    if MG.triton is None or MU._GROUPED_MM_TRITON_OP is None:
        pytest.skip("gate is off without Triton / custom_op")
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *a, **k: True)
    monkeypatch.setattr(MU.sys, "platform", "linux")
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", mode)
    monkeypatch.delenv("UNSLOTH_DISABLE_MOE_TRITON", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS", raising = False)
    _mock_cap((11, 5))
    device = torch.device("cuda", 0)
    for M, E, K, N in ((20480, 512, 2560, 1280), (20480, 512, 1280, 2560)):
        assert MU._triton_grouped_mm_rows_ok(device, M, E, K, N) is flash_next
    for M, E, K, N in ((32768, 128, 2048, 1536), (32768, 128, 768, 2048)):
        assert MU._triton_grouped_mm_rows_ok(device, M, E, K, N) is e128
