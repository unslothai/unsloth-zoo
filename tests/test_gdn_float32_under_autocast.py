# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A 4-bit model loaded in float32 hands fla float32 q / k / v under bf16 autocast: about 100 times slower backward."""

import contextlib
import os
import sys
import types

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

torch = pytest.importorskip("torch")
try:
    from unsloth_zoo.temporary_patches import fla_vendor
except ImportError as _e:
    pytest.skip(f"unsloth_zoo unavailable: {_e}", allow_module_level = True)


class _Cuda(torch.Tensor):
    """A CPU tensor that says it is on a CUDA card."""

    device = property(lambda self: torch.device("cuda", 0))


def _inputs(dtype = torch.float32):
    gen = torch.Generator().manual_seed(0)
    make = lambda *shape: torch.randn(*shape, generator = gen, dtype = dtype).as_subclass(_Cuda)
    return make(1, 6, 2, 4), make(1, 6, 2, 4), make(1, 6, 2, 4), make(1, 6, 2).float(), make(1, 6, 2)


@contextlib.contextmanager
def _autocast(dtype, enabled = True):
    """torch.autocast("cuda") switches itself off on a host without a card."""
    before = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
    torch.set_autocast_enabled("cuda", enabled)
    torch.set_autocast_dtype("cuda", dtype)
    try:
        yield
    finally:
        torch.set_autocast_enabled("cuda", before[0])
        torch.set_autocast_dtype("cuda", before[1])


def _kernel(seen):
    def chunk_gated_delta_rule(
        q, k, v, g, beta, scale = None, initial_state = None, output_final_state = False, cu_seqlens = None, **kwargs
    ):
        seen.append(tuple(t.dtype for t in (q, k, v, g, beta)))
        return v * 2, None

    return chunk_gated_delta_rule


bf16, fp32 = torch.bfloat16, torch.float32


CORE = "unsloth.models._block_compile"


@pytest.fixture(autouse = True)
def _no_core(monkeypatch):
    monkeypatch.delitem(sys.modules, CORE, raising = False)


@pytest.mark.parametrize("packed", [False, True])
def test_float32_inputs_run_in_bf16_under_bf16_autocast(packed):
    seen = []
    run = fla_vendor._make_cpu_gated_delta_rule(_kernel(seen), recurrent = False)
    q, k, v, g, beta = _inputs()
    extra = {"cu_seqlens": torch.tensor([0, 3, 6])} if packed else {}
    v.requires_grad_()
    with _autocast(bf16):
        by_position = run(q, k, v, g, beta, **extra)[0]
        by_name = run(q = q, k = k, v = v, g = g, beta = beta, **extra)[0]
    assert seen == [(bf16, bf16, bf16, fp32, bf16)] * 2
    assert by_position.dtype == by_name.dtype == fp32
    assert torch.equal(by_position, by_name)
    by_position.sum().backward()
    assert v.grad.dtype == fp32


def test_other_calls_stay_as_they_are(monkeypatch):
    seen = []
    run = fla_vendor._make_cpu_gated_delta_rule(_kernel(seen), recurrent = False)
    exact = [(fp32,) * 5]
    run(*_inputs())
    assert seen == exact, "autocast off"
    with _autocast(torch.float16):
        run(*_inputs())
    assert seen == exact * 2, "float16 autocast"
    with _autocast(bf16):
        with _autocast(bf16, enabled = False):
            run(*_inputs())
        assert seen == exact * 3, "a region that switches autocast off"
        run(*_inputs(), output_final_state = True)
        run(*_inputs(), initial_state = torch.zeros(1, 2, 4, 4))
        assert seen == exact * 5, "generation"
        out = run(*_inputs(bf16))[0]
        assert seen[-1] == (bf16, bf16, bf16, fp32, bf16) and out.dtype == bf16
        monkeypatch.setattr(fla_vendor, "_GDN_AUTOCAST", False)
        run(*_inputs())
    assert seen[-1:] == exact, "UNSLOTH_GDN_AUTOCAST=0"


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("core, expected", [("none", bf16), ("older", fp32), ("new", bf16)])
def test_an_older_unsloth_keeps_float32(monkeypatch, core, expected, compiled):
    # Its self-check compares a float32 kernel with this one: in bf16 they differ and the compiled kernel is switched off.
    if core != "none":
        module = types.ModuleType(CORE)
        if core == "new":
            module._GDN_AUTOCAST = [True]
        monkeypatch.setitem(sys.modules, CORE, module)
    if compiled:
        lowers = torch.compile(lambda x: x + fla_vendor._core_lowers_too(), backend = "eager", fullgraph = True)
        assert bool(lowers(torch.zeros(1))) == (expected == bf16)
        return
    seen = []
    with _autocast(bf16):
        out = fla_vendor._make_cpu_gated_delta_rule(_kernel(seen), recurrent = False)(*_inputs())[0]
    assert seen == [(expected, expected, expected, fp32, expected)] and out.dtype == fp32
