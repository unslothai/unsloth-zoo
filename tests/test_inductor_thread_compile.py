# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth_zoo/inductor_thread_compile.py: with one Inductor compile worker (Windows, a container pinned to one GPU) a
graph's Triton kernels are compiled on threads first; Inductor's own path runs unchanged afterwards."""

import os
import subprocess
import sys
import threading

import pytest
import torch

import unsloth_zoo.inductor_thread_compile as thread_compile

inductor_config = pytest.importorskip("torch._inductor.config")
_SWITCHES = (
    "UNSLOTH_THREADED_KERNEL_COMPILE", "UNSLOTH_COMPILE_THREADS", "TORCHINDUCTOR_COMPILE_THREADS",
    "UNSLOTH_FORCE_SINGLE_COMPILE_WORKER", "TRITON_INTERPRET",
)


@pytest.fixture(autouse = True)
def _one_worker(monkeypatch):
    import unsloth_zoo.temporary_patches.common as common

    for name in _SWITCHES:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(common, "_USER_COMPILE_THREADS", (None, None))
    before = inductor_config.compile_threads
    inductor_config.compile_threads = 1
    monkeypatch.setattr(thread_compile, "_cpu_count", lambda: 6)
    yield
    inductor_config.compile_threads = before


def _fake_class(log, fail = ()):
    class AsyncCompile:
        def triton(self, kernel_name, source_code, device_str = "cuda"):
            log.append(("build", kernel_name, threading.current_thread() is threading.main_thread()))
            if kernel_name in fail:
                raise ValueError(kernel_name)
            return f"kernel {kernel_name}"

        def wait(self, scope):
            log.append(("wait", sorted(k for k, v in scope.items() if isinstance(v, str))))

    assert thread_compile._patch_class(AsyncCompile)
    return AsyncCompile


def test_kernels_are_compiled_together_and_then_built_by_inductor(monkeypatch):
    monkeypatch.setenv("UNSLOTH_THREADED_KERNEL_COMPILE", "3")
    log, together = [], threading.Barrier(3, timeout = 30)

    def fill(name, source, device):
        together.wait()   # raises unless three run at the same time
        log.append(("fill", name))

    monkeypatch.setattr(thread_compile, "_fill_cache", fill)
    compiler, before = _fake_class(log)(), thread_compile.threaded_kernel_count()
    scope = {n: compiler.triton(n, f"source {n}") for n in ("a", "b", "c")}
    scope["again"] = compiler.triton("a", "source a", device_str = "cuda")
    scope["other"] = 5
    compiler.wait(scope)
    assert scope == {"a": "kernel a", "b": "kernel b", "c": "kernel c", "again": "kernel a", "other": 5}
    assert thread_compile.threaded_kernel_count() - before == 3   # one per source
    assert [x for x in log if x[0] == "build"] == [("build", n, True) for n in ("a", "b", "c", "a")]
    assert log[-1] == ("wait", ["a", "again", "b", "c"])


def test_a_failing_thread_leaves_the_kernel_to_inductor(monkeypatch):
    monkeypatch.setenv("UNSLOTH_THREADED_KERNEL_COMPILE", "2")
    monkeypatch.setattr(thread_compile, "_load_kernel", lambda *a: 1 / 0)
    compiler = _fake_class([], fail = ("bad",))()
    scope = {"good": compiler.triton("good", "source good")}
    compiler.wait(scope)
    assert scope == {"good": "kernel good"}
    scope = {"bad": compiler.triton("bad", "source bad")}
    with pytest.raises(ValueError, match = "bad"):
        compiler.wait(scope)


def test_a_failing_kernel_stops_the_queued_ones(monkeypatch):
    monkeypatch.setenv("UNSLOTH_THREADED_KERNEL_COMPILE", "2")
    release, filled = threading.Event(), []

    def fill(name, source, device):
        if name != "bad":
            release.wait(30)
        filled.append(name)

    monkeypatch.setattr(thread_compile, "_fill_cache", fill)
    compiler = _fake_class([], fail = ("bad",))()
    scope = {n: compiler.triton(n, f"source {n}") for n in ("bad", "b", "c", "queued")}
    with pytest.raises(ValueError, match = "bad"):
        compiler.wait(scope)
    release.set()
    for _ in range(2):
        thread_compile._pool(2).submit(int).result()
    assert "queued" not in filled


def test_a_multi_kernel_gets_the_built_kernels(monkeypatch):
    from torch._inductor.codegen.multi_kernel import MultiKernelCall

    monkeypatch.setenv("UNSLOTH_THREADED_KERNEL_COMPILE", "2")
    monkeypatch.setattr(thread_compile, "_fill_cache", lambda *a: None)
    log = []
    compiler = _fake_class(log)()
    scope = {n: compiler.triton(n, f"source {n}") for n in ("a", "b")}
    scope["multi"] = multi = MultiKernelCall.__new__(MultiKernelCall)
    multi._kernels = [scope["a"], scope["b"]]
    assert multi.kernels == ["kernel a", "kernel b"]
    compiler.wait(scope)
    assert (scope["a"], scope["b"]) == ("kernel a", "kernel b")
    assert len([x for x in log if x[0] == "build"]) == 2   # one object each, as without threads


def test_threads_see_the_callers_inductor_config(monkeypatch):
    monkeypatch.setenv("UNSLOTH_THREADED_KERNEL_COMPILE", "2")
    seen = []
    monkeypatch.setattr(thread_compile, "_fill_cache", lambda *a: seen.append(inductor_config.max_autotune_gemm_backends))
    compiler = _fake_class([])()
    with inductor_config.patch({"max_autotune_gemm_backends": "ATEN"}):
        scope = {"a": compiler.triton("a", "source config")}
        compiler.wait(scope)
    assert seen == ["ATEN"]


@pytest.mark.parametrize(
    "platform, env, workers, expected",
    [
        ("win32", {}, 1, 6),
        ("win32", {"UNSLOTH_THREADED_KERNEL_COMPILE": "0"}, 1, 1),
        ("win32", {"UNSLOTH_THREADED_KERNEL_COMPILE": "9"}, 1, 9),
        ("win32", {"user": 1}, 1, 1),
        ("win32", {"user": 3}, 1, 3),
        ("win32", {"TRITON_INTERPRET": "1"}, 1, 1),
        ("win32", {}, 8, 1),   # a worker pool is on
        ("linux", {}, 1, 1),
        ("linux", {"UNSLOTH_FORCE_SINGLE_COMPILE_WORKER": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1"}, 1, 6),
        ("linux", {"UNSLOTH_FORCE_SINGLE_COMPILE_WORKER": "1", "UNSLOTH_COMPILE_THREADS": "1"}, 1, 1),
        ("linux", {"UNSLOTH_FORCE_SINGLE_COMPILE_WORKER": "1", "UNSLOTH_COMPILE_THREADS": "2"}, 1, 2),
    ],
)
def test_when_threads_are_used(monkeypatch, platform, env, workers, expected):
    import unsloth_zoo.temporary_patches.common as common

    env = dict(env)
    monkeypatch.setattr(common, "_USER_COMPILE_THREADS", (env.pop("user", None), None))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "platform", platform)
    inductor_config.compile_threads = workers
    assert thread_compile._thread_count() == expected


def test_off_keeps_inductors_own_result(monkeypatch):
    monkeypatch.setenv("UNSLOTH_THREADED_KERNEL_COMPILE", "0")
    log = []
    assert _fake_class(log)().triton("a", "source a") == "kernel a"
    assert log == [("build", "a", True)]


def test_installed_on_import_once():
    from torch._inductor.async_compile import AsyncCompile

    first = AsyncCompile.triton
    assert getattr(first, thread_compile._FLAG)
    assert thread_compile.patch_inductor_threaded_kernels()
    assert AsyncCompile.triton is first


_GPU_RUN = """
import os, sys, torch
import unsloth_zoo.inductor_thread_compile as t, torch._inductor.config as c
c.compile_threads = 1
def f(x, w):
    y = torch.nn.functional.gelu(x * w).softmax(-1); z = (x + 1).pow(2).mean(-1, keepdim = True)
    return (y * z).sum(0), y.cumsum(1).amax(1)
torch.manual_seed(0); x = torch.randn(64, 96, device = "cuda", requires_grad = True); w = torch.randn(96, device = "cuda", requires_grad = True)
def run(g):
    a, b = g(x, w); return [a, b, *torch.autograd.grad(a.sum() + (b * b).sum(), (x, w))]
got, want = run(torch.compile(f)), run(f)
assert all(torch.allclose(p, q, atol = 1e-5) for p, q in zip(got, want))
torch.save([p.detach().cpu() for p in got], sys.argv[1]); print("THREADED", t.threaded_kernel_count())
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU")
def test_compiled_results_are_the_same_on_a_gpu(tmp_path):
    pytest.importorskip("triton")
    outputs = []
    for value in ("0", "4"):
        out = tmp_path / f"{value}.pt"
        env = dict(
            os.environ, UNSLOTH_THREADED_KERNEL_COMPILE = value, UNSLOTH_IS_PRESENT = "1",
            TORCHINDUCTOR_CACHE_DIR = str(tmp_path / f"i{value}"), TRITON_CACHE_DIR = str(tmp_path / f"t{value}"),
        )
        run = subprocess.run([sys.executable, "-c", _GPU_RUN, str(out)], env = env, capture_output = True, text = True)
        assert run.returncode == 0, run.stderr[-3000:]
        count = int(run.stdout.rsplit("THREADED", 1)[1])
        assert (count == 0) if value == "0" else (count > 1)
        outputs.append(torch.load(out))
    assert all(torch.equal(a, b) for a, b in zip(*outputs))
