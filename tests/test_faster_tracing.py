# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth_zoo/faster_tracing.py: less Python work per compiled graph, the same graph."""

import gc
import json
import os
import subprocess
import sys

import pytest
import torch

import unsloth_zoo.faster_tracing as faster_tracing


@pytest.fixture(autouse = True)
def _patched():
    faster_tracing.patch_faster_tracing()
    yield
    torch._dynamo.reset()


def _layer(x, w):
    b, s, d = x.shape
    y = (x @ w).view(b, s, -1, 8).transpose(1, 2)
    y = torch.nn.functional.scaled_dot_product_attention(y, y, y, is_causal = True)
    return y.transpose(1, 2).reshape(b, s, d) + x


def _compile(function = _layer, fail = False):
    seen = {}

    def backend(gm, example_inputs):
        seen["threshold"], seen["code"] = gc.get_threshold(), gm.code
        seen["stacks"] = [n.meta["stack_trace"] for n in gm.graph.nodes if "stack_trace" in n.meta]
        if fail:
            raise ValueError("backend")
        return gm

    x = torch.randn(3, 5, 32)
    torch._dynamo.maybe_mark_dynamic(x, 1)
    seen["out"] = torch.compile(function, backend = backend)(x, torch.eye(32))
    return seen


_TORCH_DEFERS = hasattr(torch._dynamo.config, "gc_gen2_threshold_during_compile")


def test_collections_are_left_to_a_torch_that_defers_them():
    if not _TORCH_DEFERS:
        pytest.skip(reason = "torch before 2.15 has no setting for it")
    before = gc.get_threshold()
    assert not faster_tracing.fewer_collections_while_compiling()
    assert _compile()["threshold"][:2] == before[:2] and gc.get_threshold() == before


@pytest.mark.skipif(_TORCH_DEFERS, reason = "torch 2.15 defers full collections itself")
def test_fewer_collections_only_while_compiling():
    before = gc.get_threshold()
    seen = _compile()
    assert seen["threshold"] == (faster_tracing._GC_THRESHOLD, *before[1:])
    assert gc.get_threshold() == before


def test_threshold_returns_after_a_failed_compile():
    before, suppress = gc.get_threshold(), torch._dynamo.config.suppress_errors
    torch._dynamo.config.suppress_errors = False
    try:
        with pytest.raises(Exception, match = "backend"):
            _compile(fail = True)
    finally:
        torch._dynamo.config.suppress_errors = suppress
    assert gc.get_threshold() == before


def test_a_disabled_collector_stays_disabled():
    before = gc.get_threshold()
    gc.disable()
    try:
        assert _compile()["threshold"][:2] == before[:2]
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_stack_texts_keep_file_line_and_source():
    stacks = _compile()["stacks"]
    assert stacks
    text = "".join(stacks)
    assert "test_faster_tracing.py" in text and "scaled_dot_product_attention(y, y, y" in text
    if sys.version_info >= (3, 13):
        assert ("^^^" in text) == (sys.version_info[:2] > faster_tracing._LAST_TESTED_PYTHON)


def test_sympy_functions_have_the_larger_cache_and_the_same_results():
    import sympy
    import sympy.core.cache as cache

    if "SYMPY_CACHE_SIZE" in os.environ or "SYMPY_USE_CACHE" in os.environ:
        pytest.skip(reason = "the user set the size of the sympy cache")
    assert cache.SYMPY_CACHE_SIZE == faster_tracing._SYMPY_CACHE_SIZE
    sizes = {wrapper.cache_info().maxsize for wrapper in cache.CACHE}
    assert sizes == {faster_tracing._SYMPY_CACHE_SIZE}
    x, y = sympy.symbols("x y", integer = True, positive = True)
    assert sympy.simplify((x**2 - y**2) / (x - y)) == x + y
    assert sympy.expand((x + y) ** 3) == x**3 + 3 * x**2 * y + 3 * x * y**2 + y**3
    cache.clear_cache()
    assert all(wrapper.cache_info().currsize == 0 for wrapper in cache.CACHE)


def test_an_unknown_sympy_cache_is_left_alone(monkeypatch):
    import sympy.core.cache as cache

    for name in ("SYMPY_CACHE_SIZE", "SYMPY_USE_CACHE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(cache, "SYMPY_CACHE_SIZE", 1000)
    monkeypatch.setattr(faster_tracing, "_KNOWN_CACHEIT", ("another",))
    before = [wrapper.cache_info for wrapper in cache.CACHE]
    assert faster_tracing.raise_sympy_cache() == 0
    assert [wrapper.cache_info for wrapper in cache.CACHE] == before


@pytest.mark.skipif(_TORCH_DEFERS, reason = "torch 2.15 defers full collections itself")
def test_no_start_callback_without_an_end_callback(monkeypatch):
    from torch._dynamo import callback

    torch._dynamo.reset()
    monkeypatch.delattr(callback, "on_compile_end")
    faster_tracing.patch_faster_tracing()
    assert faster_tracing._compile_started not in callback.callback_handler.start_callbacks


def test_a_newer_python_keeps_its_stack_texts(monkeypatch):
    import traceback

    import torch._dynamo.output_graph as output_graph

    monkeypatch.setattr(output_graph, "traceback", traceback)
    monkeypatch.setattr(faster_tracing, "_LAST_TESTED_PYTHON", (3, 12))
    assert not faster_tracing.plain_stack_texts()
    assert output_graph.traceback is traceback


@pytest.mark.parametrize("other", (
    "traceback.StackSummary.from_list(a).other()",
    "traceback.StackSummary.from_list(a).format(); isinstance(b, traceback.StackSummary)",
    "traceback.StackSummary.from_list(a).format(); traceback.StackSummary.extract(b)",
))
def test_another_use_of_the_stack_summary_is_left_alone(monkeypatch, other):
    import traceback

    import torch._dynamo.output_graph as output_graph

    monkeypatch.setattr(output_graph, "traceback", traceback)
    monkeypatch.setattr("inspect.getsource", lambda _: other)
    assert not faster_tracing.plain_stack_texts()
    assert output_graph.traceback is traceback


_RUN = """
import json, os, sys, torch, sympy
import unsloth_zoo.faster_tracing as f
sys.path.insert(0, {tests!r})
import test_faster_tracing as t
f.patch_faster_tracing()
torch.manual_seed(0); s = t._compile()
import sympy.core.cache as c, torch._dynamo.output_graph as o, traceback
print("RUN", json.dumps(dict(code = s["code"], out = s["out"].tolist(), size = c.SYMPY_CACHE_SIZE, plain = o.traceback is traceback, first = s["threshold"][0])))
"""


def _run(**env):
    env = dict({k: v for k, v in os.environ.items() if k != "SYMPY_CACHE_SIZE"}, UNSLOTH_IS_PRESENT = "1", **env)
    code = _RUN.format(tests = os.path.dirname(os.path.abspath(__file__)))
    run = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.rsplit("RUN ", 1)[1])


def test_off_switch_user_size_and_the_same_graph():
    on, off, user = _run(), _run(UNSLOTH_FASTER_TRACING = "0"), _run(SYMPY_CACHE_SIZE = "2000")
    assert on["code"] == off["code"] == user["code"]
    assert on["out"] == off["out"] == user["out"]
    assert (on["size"], off["size"], user["size"]) == (faster_tracing._SYMPY_CACHE_SIZE, 1000, 2000)
    assert off["plain"] and off["first"] < faster_tracing._GC_THRESHOLD
    assert on["first"] == (off["first"] if _TORCH_DEFERS else faster_tracing._GC_THRESHOLD)


def _decorated(monkeypatch, wrap):
    """Compile _layer for the CPU with torch's own check in place, `wrap` around the function that builds a tensor."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    info = FakeTensorMode._get_output_info_for_cache_entry
    monkeypatch.setattr(FakeTensorMode, "_get_output_info_for_cache_entry", getattr(info, "__wrapped__", info))
    monkeypatch.setattr(FakeTensorMode, "_output_from_cache_entry", wrap(FakeTensorMode._output_from_cache_entry))
    return FakeTensorMode


def test_the_reused_tensors_have_the_dispatch_keys_of_the_real_ones(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode, FakeTensor

    built = []

    def count(build):
        def counted(mode, *args):
            built.append(build(mode, *args))
            return built[-1]
        return counted

    def graph(function, x):
        code = []
        def backend(gm, example_inputs):
            code.append(gm.code)
            return gm
        from torch._dynamo.backends.common import aot_autograd
        torch.compile(function, backend = aot_autograd(fw_compiler = backend, bw_compiler = backend), dynamic = True)(x).sum().backward()
        return code

    def function(x):
        y = x.view(x.shape[0], -1, 4).transpose(1, 2)
        z = torch.view_as_complex(torch.stack([y.float(), y.float()], -1)).conj()
        return (torch.view_as_real(z.resolve_conj()).sum(-1) + y[:, :1].expand_as(y) * 2).to(x.dtype).softmax(-1)

    def x(): return torch.randn(3, 8, requires_grad = True)

    mode = _decorated(monkeypatch, count)
    plain, plain_count = graph(function, x()), len(built)
    torch._dynamo.reset()
    mode.cache_clear() if hasattr(mode, "cache_clear") else None
    built.clear()
    assert faster_tracing.one_tensor_per_kind()
    # Every reused answer against the tensor torch would have built.
    patched = FakeTensorMode._get_output_info_for_cache_entry
    cells = dict(zip(patched.__code__.co_freevars, patched.__closure__))
    reuse, wrong, asked = cells["reuse"].cell_contents, [], []
    build = cells["reuse"].cell_contents.__closure__[reuse.__code__.co_freevars.index("build")].cell_contents

    def compare(owner, *args):
        got = reuse(owner, *args)
        asked.append(got)
        if isinstance(got, FakeTensor):
            count_before = len(built)
            if torch._C._dispatch_key_set(got) != torch._C._dispatch_key_set(build(owner, *args)):
                wrong.append(args)
            del built[count_before:]
        return got

    cells["reuse"].cell_contents = compare
    fast = graph(function, x())
    cells["reuse"].cell_contents = reuse
    assert fast == plain
    assert asked and not wrong
    assert len(built) < plain_count


def test_a_cache_hit_still_builds_its_own_tensor():
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert faster_tracing.one_tensor_per_kind()
    FakeTensorMode.cache_clear()
    with FakeTensorMode() as mode:
        a, b, c = torch.ones(2, 3), torch.ones(4, 5), torch.ones(2, 3)
        results = [x + 1 for x in (a, b, c, a)]
    assert [tuple(r.shape) for r in results] == [(2, 3), (4, 5), (2, 3), (2, 3)]
    assert len({id(r) for r in results}) == 4
    assert "_output_from_cache_entry" not in mode.__dict__


def test_a_torch_that_uses_the_tensor_otherwise_is_left_alone(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    info = FakeTensorMode._get_output_info_for_cache_entry
    monkeypatch.setattr(FakeTensorMode, "_get_output_info_for_cache_entry", getattr(info, "__wrapped__", info))
    monkeypatch.setattr("inspect.getsource", lambda _: "synth_output = self._output_from_cache_entry(a); use(synth_output.shape)")
    assert not faster_tracing.one_tensor_per_kind()
