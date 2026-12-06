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
"""UNSLOTH_MOE_NF4_FUSED=auto chooses fused vs dequant inside one opaque op: crossing the row cap never recompiles."""
import pytest
import torch

pytest.importorskip("triton")
from unsloth_zoo.temporary_patches import moe_nf4_grouped as ng  # noqa: E402

if ng._AUTO_OP is None:
    pytest.skip("torch.library.custom_op unavailable", allow_module_level = True)

E_, K_, N_ = 4, 64, 32


def _stack(nested):
    torch.manual_seed(0)
    numel = E_ * K_ * N_
    packed = torch.randint(0, 256, (numel // 2,), dtype = torch.uint8)
    if nested:
        absmax = torch.randint(0, 256, (numel // 64,), dtype = torch.uint8)
        code2 = torch.linspace(-1, 1, 256)
        absmax2 = torch.rand(1) + 0.5
        offset = torch.tensor([0.01])
    else:
        absmax = torch.rand(numel // 64) + 0.5
        code2 = absmax2 = offset = absmax
    code = torch.linspace(-1, 1, 16)
    return packed, absmax, code, absmax2, code2, offset


@pytest.fixture
def cpu_paths(monkeypatch):
    """Both branches on CPU: the fused kernel's torch twin and a dequant + per-expert matmul."""
    seen = []

    def fused(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j, bs, bs2, nested, w_dtype):
        seen.append("fused")
        return ng._launch_eager(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                                bs, bs2, nested, w_dtype)

    def dequant(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j, bs, bs2, nested, w_dtype):
        seen.append("dequant")
        return ng._launch_eager(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                                bs, bs2, nested, w_dtype)

    monkeypatch.setattr(ng, "_launch", fused)
    monkeypatch.setattr(ng, "_dequant_grouped_mm", dequant)
    return seen


def _call(x, st, ends, max_rows):
    packed, absmax, code, absmax2, code2, offset = st
    nested = absmax.dtype == torch.uint8
    return ng._AUTO_OP(x, packed, absmax, code, absmax2, code2, offset, ends, K_, N_, True, 64,
                       256 if nested else 1, nested, 2, max_rows)


@pytest.mark.parametrize("nested", [True, False])
def test_branch_follows_runtime_rows(cpu_paths, nested):
    st = _stack(nested)
    for rows, want in ((8, "fused"), (16, "fused"), (17, "dequant"), (64, "dequant")):
        x = torch.randn(rows, K_)
        ends = torch.linspace(rows // E_, rows, E_).round().to(torch.int32)
        ends[-1] = rows
        cpu_paths.clear()
        y = _call(x, st, ends, 4)   # cap 4 rows per expert = 16 rows
        assert cpu_paths == [want] and y.shape == (rows, N_)


def test_backward_uses_the_same_rule(cpu_paths):
    st = _stack(True)
    for rows, want in ((12, "fused"), (40, "dequant")):
        x = torch.randn(rows, K_, requires_grad = True)
        ends = torch.tensor([rows // 4, rows // 2, 3 * rows // 4, rows], dtype = torch.int32)
        cpu_paths.clear()
        _call(x, st, ends, 4).sum().backward()
        assert cpu_paths == [want, want] and x.grad.shape == x.shape


def test_crossing_the_cap_does_not_recompile(cpu_paths):
    from torch._dynamo.testing import CompileCounter
    torch._dynamo.reset()
    st = _stack(True)
    cnt = CompileCounter()

    @torch.compile(backend = cnt, dynamic = True)
    def f(x, ends):
        return _call(x, st, ends, 4) * 2

    for rows in (8, 12, 40, 64, 9):
        x = torch.randn(rows, K_)
        ends = torch.tensor([rows // 4, rows // 2, 3 * rows // 4, rows], dtype = torch.int32)
        f(x, ends)
    assert cnt.frame_count == 1
    assert set(cpu_paths) == {"fused", "dequant"}


def test_python_side_choice_would_recompile():
    """The control: the shipped Python-side `rows <= cap * E` guard compiles one frame per side of the cap."""
    from torch._dynamo.testing import CompileCounter
    torch._dynamo.reset()
    cnt = CompileCounter()

    @torch.compile(backend = cnt, dynamic = True)
    def f(x):
        if ng.nf4_auto_fused(x.shape[0], E_):
            return x * 2
        return x * 3

    for rows in (8, 12, 2048, 4096):
        f(torch.randn(rows, K_))
    assert cnt.frame_count == 2


def test_in_op_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_IN_OP", raising = False)
    assert ng.nf4_auto_in_op() is True
    monkeypatch.setenv("UNSLOTH_MOE_NF4_AUTO_IN_OP", "0")
    assert ng.nf4_auto_in_op() is False


def test_cap_by_capability(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")   # explicit auto: the per-capability caps
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None: (8, 0))
    assert ng.nf4_auto_max_rows(cuda) == 32
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None: (8, 9))
    assert ng.nf4_auto_max_rows(cuda) == 128
    assert ng.nf4_auto_max_rows() == ng.AUTO_MAX_ROWS
    monkeypatch.setenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", "32")
    assert ng.nf4_auto_max_rows(cuda) == 32


def _cap(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None: cap)
    monkeypatch.setattr(ng, "_DEFAULT_AUTO_ROWS", {})   # restored (real cache untouched) on teardown


def test_default_mode_is_auto_only_on_sm120(monkeypatch):
    """UNSLOTH_MOE_NF4_FUSED unset: fused auto (64 rows per expert) only on sm120 / sm121, measured on a whole step."""
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    cuda = torch.device("cuda", 0)
    assert ng.nf4_fused_mode() == "0"
    assert ng.nf4_fused_mode(torch.device("cpu")) == "0"
    for cap, mode in (((7, 5), "0"), ((8, 0), "0"), ((8, 9), "0"), ((9, 0), "0"), ((10, 0), "0"), ((12, 0), "auto"),
                      ((12, 1), "auto")):
        _cap(monkeypatch, cap)
        assert ng.nf4_fused_mode(cuda) == mode, cap
    _cap(monkeypatch, (12, 0))
    assert ng.nf4_auto_max_rows(cuda) == 64
    assert ng.nf4_auto_fused(64 * 256, 256, cuda) and not ng.nf4_auto_fused(64 * 256 + 1, 256, cuda)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: True)
    monkeypatch.setattr(ng, "_DEFAULT_AUTO_ROWS", {})
    assert ng.nf4_fused_mode(cuda) == "0"


def test_explicit_setting_wins_over_the_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    cuda = torch.device("cuda", 0)
    _cap(monkeypatch, (12, 0))
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")         # kill switch
    assert ng.nf4_fused_mode(cuda) == "0"
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")      # explicit auto keeps the old per-capability caps
    assert ng.nf4_fused_mode(cuda) == "auto" and ng.nf4_auto_max_rows(cuda) == ng.AUTO_MAX_ROWS
    _cap(monkeypatch, (8, 9))
    assert ng.nf4_fused_mode(cuda) == "auto"


def test_default_auto_keeps_the_python_side_choice(monkeypatch):
    """Above the cap the default never routes into the in-op dequant branch (no LoRA fold / kept base there)."""
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_IN_OP", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    calls = []
    monkeypatch.setattr(ng, "_AUTO_OP", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(ng, "nf4_grouped_spec", lambda *a, **k: calls.append("spec"))

    class Inputs:
        shape, device, dtype = (65 * 4, 8), torch.device("cuda", 0), torch.bfloat16

        def dim(self):
            return 2

    offsets = torch.zeros(4, dtype = torch.int32)
    assert ng.maybe_nf4_grouped_mm(Inputs(), offsets, None, None) is None
    assert calls == []   # above 64 rows per expert: back to the caller's regular path, no spec, no in-op call


def test_production_caller_takes_the_default(monkeypatch):
    """moe_utils._nf4_fused_base_mm (gate/up and down projections) reaches the fused dispatcher with the flag unset on
    sm120 at or below the cap, and not on other GPUs or with the kill switch."""
    from unsloth_zoo.temporary_patches import moe_utils as mu
    monkeypatch.delenv("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda s: True)
    monkeypatch.setattr(mu, "_expert_cache_module", lambda: None)
    seen = []
    monkeypatch.setattr(ng, "maybe_nf4_grouped_mm", lambda inputs, *a, **k: seen.append(inputs.shape[0]) or "fused")

    class Inputs:
        device, dtype = torch.device("cuda", 0), torch.bfloat16

        def __init__(self, rows):
            self.shape = (rows, 8)

    class NF4:
        pass

    monkeypatch.setattr(mu, "Params4bit", NF4)
    offsets = torch.zeros(4, dtype = torch.int32)

    def call(rows, source = None):
        return mu._nf4_fused_base_mm(Inputs(rows), offsets, NF4() if source is None else source, "gate_up", 8, "qwen4_moe", None)

    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    _cap(monkeypatch, (12, 0))
    assert call(64 * 4) == "fused" and seen == [256]
    assert call(64 * 4 + 1) is None and seen == [256]      # above the cap: the regular dequant path
    assert call(16, torch.zeros(4, 8, 8, dtype = torch.bfloat16)) is None and seen == [256]   # 16-bit stack
    _cap(monkeypatch, (8, 0))
    assert call(16) is None and seen == [256]
    _cap(monkeypatch, (12, 0))
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    assert call(16) is None and seen == [256]


def test_explicit_off_never_imports_the_kernel_module(monkeypatch):
    import builtins
    from unsloth_zoo.temporary_patches import moe_utils as mu
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    real_import = builtins.__import__

    def guarded(name, *a, **k):
        if name.endswith("moe_nf4_grouped"):
            raise RuntimeError("0 active drivers")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert mu._nf4_fused_base_mm(torch.zeros(4, 8), torch.zeros(2, dtype = torch.int32), object(), "down", 8, "x", None) is None
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")
    assert mu._nf4_fused_base_mm(torch.zeros(4, 8), torch.zeros(2, dtype = torch.int32), object(), "down", 8, "x", None) is None


def test_cold_default_lookup_does_not_recompile(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    cuda = torch.device("cuda", 0)

    def step(x):
        return x * 2 if ng.nf4_fused_mode(cuda) == "auto" else x - 1

    torch._dynamo.reset()
    run = torch.compile(step, backend = backend, fullgraph = True)
    x = torch.randn(4)
    assert torch.equal(run(x), x * 2) and torch.equal(run(x), x * 2)
    assert len(frames) == 1
    torch._dynamo.reset()


@pytest.mark.parametrize("env, value", [("UNSLOTH_MOE_EXPERT_CACHE", "1"), ("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1"),
                                        ("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "4")])
def test_default_steps_aside_for_an_explicit_dequant_policy(monkeypatch, env, value):
    if env == "UNSLOTH_MOE_EXPERT_CACHE" and ng._parse_expert_cache_mode is None:
        pytest.skip(reason = "expert cache module not importable in this build, so UNSLOTH_MOE_EXPERT_CACHE is inert")
    for name in ("UNSLOTH_MOE_NF4_FUSED", "UNSLOTH_MOE_EXPERT_CACHE", "UNSLOTH_MOE_SELECTIVE_DEQUANT",
                 "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    cuda = torch.device("cuda", 0)
    assert ng.nf4_fused_mode(cuda) == "auto"
    monkeypatch.setenv(env, value)
    assert ng.nf4_fused_mode(cuda) == "0"
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "auto")
    assert ng.nf4_fused_mode(cuda) == "auto"


@pytest.mark.parametrize("traced", ["0", "1"])
def test_compiled_default_ignores_an_expert_cache_it_cannot_reach(monkeypatch, traced):
    # The expert cache declines compiled callers unless UNSLOTH_MOE_EXPERT_CACHE_TRACED=1, so only then may the
    # cache opt-in turn the sm120 default off inside a compiled region; eager callers still defer to the cache.
    if ng._parse_expert_cache_mode is None:
        pytest.skip(reason = "expert cache module not importable in this build, so UNSLOTH_MOE_EXPERT_CACHE is inert")
    for name in ("UNSLOTH_MOE_NF4_FUSED", "UNSLOTH_MOE_SELECTIVE_DEQUANT", "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE_TRACED", traced)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    _cap(monkeypatch, (12, 0))
    cuda = torch.device("cuda", 0)
    assert ng.nf4_fused_mode(cuda) == "0"

    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    def step(x):
        return x * 2 if ng.nf4_fused_mode(cuda) == "auto" else x - 1

    torch._dynamo.reset()
    run = torch.compile(step, backend = backend, fullgraph = True)
    x = torch.randn(4)
    want = x - 1 if traced == "1" else x * 2
    assert torch.equal(run(x), want)
    assert len(frames) == 1
    torch._dynamo.reset()


def test_fp4_stacks_skip_the_nf4_row_cap(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils as mu
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.setattr(ng, "is_rocm_torch", lambda t = None: False)
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda s: True)
    monkeypatch.setattr(mu, "_expert_cache_module", lambda: None)
    _cap(monkeypatch, (12, 0))
    asked = []
    monkeypatch.setattr(ng, "nf4_auto_fused", lambda *a: asked.append(a) or True)
    monkeypatch.setattr(ng, "maybe_nf4_grouped_mm", lambda *a, **k: "fused")

    class QS:
        quant_type = "fp4"

    class FP4:
        quant_state = QS()

    monkeypatch.setattr(mu, "Params4bit", FP4)

    class Inputs:
        device, dtype, shape = torch.device("cuda", 0), torch.bfloat16, (16, 8)

    assert mu._nf4_fused_base_mm(Inputs(), torch.zeros(4, dtype = torch.int32), FP4(), "gate_up", 8, "x", None) is None
    assert asked == []
