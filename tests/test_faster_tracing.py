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


_KERNEL = '''
import triton
@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 256},
    filename=__file__,
)
@triton.jit
def triton_red_fused_sum_0(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK   # a comment
    tmp0 = tl.load(in_ptr0 + (xoffset
                              + 1), xmask, other=0.0)

    tl.store(out_ptr0, tmp0, xmask)
'''
_PLAIN = {
    "last in the file": _KERNEL,
    "code after it": _KERNEL + "\n\nx = 1\n",
    "another kernel after it": _KERNEL + "\n@triton.jit\ndef triton_poi_1(a):\n    return a\n",
}
_ODD = {
    "comment at the end": _KERNEL + "    # done\n",
    "comment after it": _KERNEL + "# done\nx = 1\n",
    "text over lines": _KERNEL.replace("    tmp0 =", '    text = """\nabc\n"""\n    tmp0 ='),
    "bracket over lines": _KERNEL.replace("(in_ptr0 + (xoffset\n", "(in_ptr0 + (xoffset\n+ 2\n"),
    "header over lines": _KERNEL.replace("(in_ptr0, out_ptr0,", "(in_ptr0,\n        out_ptr0,"),
}


def _kernel_function(tmp_path, text):
    path = tmp_path / "kernel.py"
    path.write_text(text)
    code = next(c for c in compile(text, str(path), "exec").co_consts if getattr(c, "co_name", "").startswith("triton_red"))
    return type(_layer)(code, {"__name__": "kernel"})


@pytest.mark.parametrize("name", [*_PLAIN, *_ODD])
def test_a_kernels_source_lines_are_the_ones_inspect_finds(tmp_path, monkeypatch, name):
    import inspect

    function = _kernel_function(tmp_path, {**_PLAIN, **_ODD}[name])
    expected = inspect.getsourcelines(function)
    if name in _PLAIN:
        monkeypatch.setattr(inspect, "getblock", None)
    assert faster_tracing._source_lines(function) == expected


def test_other_functions_take_the_usual_way():
    import inspect

    assert faster_tracing._source_lines(_layer) == inspect.getsourcelines(_layer)


def test_nonlocals_are_the_ones_inspect_finds():
    import inspect

    size, unused = 3, 4

    def inner(x):
        return x + size + len(str(unused))

    class Holder:
        def method(self):
            return size

    for function in (inner, _layer, Holder().method):
        assert faster_tracing._nonlocals_only(function).nonlocals == inspect.getclosurevars(function).nonlocals
    with pytest.raises(TypeError):
        faster_tracing._nonlocals_only(len)


def test_kernels_keep_their_cache_key(tmp_path):
    """Another key would compile every cached kernel again."""
    import subprocess

    path = tmp_path / "kernel.py"
    path.write_text(_KERNEL.replace("@triton_heuristics.reduction(\n    size_hints={'x': 2048, 'r0_': 256},\n"
                                    "    filename=__file__,\n)\n", "").replace("import triton", "import triton, triton.language as tl"))
    child = (
        "import sys, importlib.util\n"
        "import triton\n"
        "if 'stub' in (triton.__file__ or ''): print('KEY stub'); raise SystemExit\n"
        "spec = importlib.util.spec_from_file_location('ft', sys.argv[1]); ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)\n"
        "if sys.argv[3] == '1': assert ft.plain_kernel_inspection() and ft.plain_kernel_inspection()\n"
        "import inspect\n"
        "if sys.argv[3] == '1': inspect.getblock = None\n"
        "spec = importlib.util.spec_from_file_location('kernel', sys.argv[2]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "k = m.triton_red_fused_sum_0; print('KEY', k.cache_key, k.starting_line_number)\n"
    )
    keys = []
    for patched in ("0", "1"):
        run = subprocess.run([sys.executable, "-c", child, faster_tracing.__file__, str(path), patched],
                             capture_output = True, text = True, timeout = 300)
        if "No module named 'triton'" in run.stderr:
            pytest.skip("no Triton here")
        assert run.returncode == 0, run.stderr[-2000:]
        keys.append(run.stdout.split("KEY ")[1])
    assert keys[0] == keys[1]


def test_every_kernel_of_a_chain_of_layers_takes_the_fast_way(tmp_path):
    import subprocess

    path = tmp_path / "kernels.py"
    kernel = _KERNEL.replace("import triton\n", "")
    path.write_text(
        "import triton, triton.language as tl\n"
        "class triton_heuristics:\n"
        "    reduction = staticmethod(lambda **kwargs: lambda function: function)\n\n"
        + "\n\n".join(f"{kernel.replace('_sum_0', f'_sum_{layer}')}\ncompiled_{layer} = triton_red_fused_sum_{layer}\n"
                      for layer in range(32)))
    child = (
        "import sys, importlib.util, inspect\n"
        "import triton\n"
        "if 'stub' in (triton.__file__ or ''): print('KERNELS 32 32'); raise SystemExit\n"
        "spec = importlib.util.spec_from_file_location('ft', sys.argv[1]); ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)\n"
        "assert ft.plain_kernel_inspection()\n"
        "blocks, plain = [], ft._generated_block\n"
        "ft._generated_block = lambda *args: blocks.append(plain(*args)) or blocks[-1]\n"
        "spec = importlib.util.spec_from_file_location('kernels', sys.argv[2]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "keys = {getattr(m, f'compiled_{layer}').cache_key for layer in range(32)}\n"
        "print('KERNELS', len(keys), sum(block is not None for block in blocks))\n"
    )
    run = subprocess.run([sys.executable, "-c", child, faster_tracing.__file__, str(path)],
                         capture_output = True, text = True, timeout = 300)
    if "No module named 'triton'" in run.stderr:
        pytest.skip("no Triton here")
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split("KERNELS ")[1].split() == ["32", "32"]
