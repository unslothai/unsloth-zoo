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
"""Triton's Autotuner.run keeps the call's arguments in self.nargs and resets them to None on
return, so two threads tuning the same kernel at once crash. CPU only: the kernel is a stub and
the benchmark function is injected, the Autotuner itself is Triton's real class."""

import importlib.util
import pathlib
import threading

import pytest

triton = pytest.importorskip("triton")
from triton.runtime.autotuner import Autotuner  # noqa: E402

_MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo/triton_autotune_lock.py"


def _load_lock_module():
    spec = importlib.util.spec_from_file_location("_unsloth_triton_autotune_lock_under_test", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stub_kernel(x, n):
    pass


class _StubKernel:
    """Stands in for a JITFunction: Autotuner only needs .run and the wrapped .fn chain."""

    def __init__(self):
        self.fn = stub_kernel  # Autotuner walks .fn down to a plain function
        self.launches = 0

    def run(self, *args, **kwargs):
        self.launches += 1


def _race(autotuner_cls):
    """Thread A is mid-benchmark (self.nargs set) while thread B tunes and returns (nargs = None).

    Returns the exceptions each thread raised. Without serialization A's next config benchmark
    reads self.nargs == None and raises TypeError. With the lock B waits; A's wait for B times
    out, A finishes, then B runs.
    """
    a_benchmarking = threading.Event()
    b_finished = threading.Event()
    a_thread = {}

    def do_bench(kernel_call, quantiles=None, **_):
        kernel_call()
        if threading.current_thread() is a_thread.get("t") and not a_benchmarking.is_set():
            a_benchmarking.set()
            b_finished.wait(timeout=1.0)
        return [1.0, 1.0, 1.0] if quantiles else 1.0

    kernel = _StubKernel()
    configs = [triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 32})]
    tuner = autotuner_cls(
        kernel, ["x", "n"], configs, ["n"], None, None, do_bench=do_bench,
    )
    tuner.cache_results = False  # unsloth turns Triton's on-disk autotune cache on
    errors = {"a": [], "b": []}

    def run_a():
        try:
            tuner.run(object(), 64)
        except Exception as exc:
            errors["a"].append(exc)

    def run_b():
        a_benchmarking.wait(timeout=5.0)
        try:
            tuner.run(object(), 64)
        except Exception as exc:
            errors["b"].append(exc)
        finally:
            b_finished.set()

    ta = threading.Thread(target=run_a)
    tb = threading.Thread(target=run_b)
    a_thread["t"] = ta
    ta.start()
    tb.start()
    ta.join(timeout=30)
    tb.join(timeout=30)
    assert not ta.is_alive() and not tb.is_alive()
    return errors, tuner


def test_unserialized_autotuner_races():
    """Documents the defect on the installed Triton: the unlocked run loses nargs mid tuning."""
    original_run = getattr(Autotuner.run, "__wrapped__", Autotuner.run)
    original_warmup = getattr(Autotuner.warmup, "__wrapped__", Autotuner.warmup)

    class Unlocked(Autotuner):
        run = original_run
        warmup = original_warmup

    errors, _ = _race(Unlocked)
    if not errors["a"]:
        pytest.skip("this Triton no longer shares nargs across threads")
    assert isinstance(errors["a"][0], TypeError)


def test_autotune_lock_serializes_concurrent_tuning():
    module = _load_lock_module()
    assert module.install_autotune_lock() is True
    assert getattr(Autotuner.run, "_unsloth_autotune_locked", False)
    assert getattr(Autotuner.warmup, "_unsloth_autotune_locked", False)
    errors, tuner = _race(Autotuner)
    assert errors == {"a": [], "b": []}
    assert tuner.nargs is None
    assert len(tuner.cache) == 1


def test_autotune_lock_is_idempotent_and_reentrant():
    module = _load_lock_module()
    module.install_autotune_lock()
    run_once = Autotuner.run
    # A second copy of the module (a reload) must not stack a second wrapper.
    assert _load_lock_module().install_autotune_lock() is True
    assert Autotuner.run is run_once
    assert not getattr(run_once.__wrapped__, "_unsloth_autotune_locked", False)
    # A hook that launches another autotuned kernel on the same thread must not deadlock.
    inner = Autotuner(_StubKernel(), ["x"], [triton.Config({"B": 1})], [], None, None,
                      do_bench=lambda fn, quantiles=None, **_: [1.0, 1.0, 1.0])
    outer_kernel = _StubKernel()
    outer_kernel.run = lambda *a, **k: inner.run(object())
    outer = Autotuner(outer_kernel, ["x"], [triton.Config({"B": 1})], [], None, None,
                      do_bench=lambda fn, quantiles=None, **_: [1.0, 1.0, 1.0])
    done = threading.Event()
    t = threading.Thread(target=lambda: (outer.run(object()), done.set()))
    t.start()
    t.join(timeout=10)
    assert done.is_set()


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_SERIALIZE_AUTOTUNE", "0")
    assert _load_lock_module().install_autotune_lock() is False


def _tuner(autotuner_cls, do_bench, configs=None, pre_hook=None):
    if configs is None:
        configs = [triton.Config({"BLOCK": 16}, pre_hook=pre_hook), triton.Config({"BLOCK": 32}, pre_hook=pre_hook)]
    tuner = autotuner_cls(_StubKernel(), ["x", "n"], configs, ["n"], None, None, do_bench=do_bench)
    tuner.cache_results = False
    return tuner


def _original_autotuner():
    original_run = getattr(Autotuner.run, "__wrapped__", Autotuner.run)
    original_warmup = getattr(Autotuner.warmup, "__wrapped__", Autotuner.warmup)

    class Unlocked(Autotuner):
        run = original_run
        warmup = original_warmup

    return Unlocked


class _Tensorish:
    def __init__(self, dtype):
        self.dtype = dtype


def test_hot_path_launches_like_triton_without_touching_nargs():
    """A tuned key launches the same config with the same arguments as Triton's run, lock free."""
    _load_lock_module().install_autotune_lock()
    bench = lambda fn, quantiles=None, **_: (fn(), [1.0, 1.0, 1.0])[1]
    ref, new = _tuner(_original_autotuner(), bench), _tuner(Autotuner, bench)
    launches = {}
    x = _Tensorish("torch.float16")
    for name, tuner in (("ref", ref), ("new", new)):
        calls = []
        tuner.fn.run = lambda *a, **k: calls.append((a, k))
        tuner.run(x, 64, grid=(1,), warmup=False)  # cold: tunes
        calls.clear()
        tuner.nargs = "sentinel"
        tuner.run(x, 64, grid=(1,), warmup=False)  # hot
        tuner.run(x, n=64, grid=(1,), warmup=False)  # hot, key passed by keyword
        launches[name] = calls
        assert list(tuner.cache) == [(64, "torch.float16")]
        if name == "new":
            assert tuner.nargs == "sentinel", "the lock free hot path must not write self.nargs"
    assert launches["ref"] == launches["new"]
    assert ref.best_config.all_kwargs() == new.best_config.all_kwargs()


def test_hot_launch_does_not_disturb_a_tuning_pass_on_another_thread():
    """Thread B launches an already tuned key while thread A tunes a new key of the same kernel.

    Triton's run sets self.nargs to B's arguments and then None under A's benchmark; the hot
    path here never writes it, and B is not blocked behind A's tuning.
    """
    _load_lock_module().install_autotune_lock()
    for autotuner_cls, expect_crash in ((_original_autotuner(), True), (Autotuner, False)):
        a_benchmarking, b_finished = threading.Event(), threading.Event()
        state = {"b_waited": None}
        a_thread = {}

        def do_bench(kernel_call, quantiles=None, **_):
            kernel_call()
            if threading.current_thread() is a_thread.get("t") and not a_benchmarking.is_set():
                a_benchmarking.set()
                state["b_waited"] = b_finished.wait(timeout=5.0)
            return [1.0, 1.0, 1.0]

        tuner = _tuner(autotuner_cls, do_bench)
        tuner.run(object(), 32)  # key (32,) is tuned on the main thread
        errors = []

        def run_a():
            try:
                tuner.run(object(), 64)  # cold key
            except Exception as exc:
                errors.append(exc)

        def run_b():
            a_benchmarking.wait(timeout=5.0)
            try:
                tuner.run(object(), 32)  # hot key
            except Exception as exc:
                errors.append(exc)
            finally:
                b_finished.set()

        ta, tb = threading.Thread(target=run_a), threading.Thread(target=run_b)
        a_thread["t"] = ta
        ta.start()
        tb.start()
        ta.join(timeout=30)
        tb.join(timeout=30)
        assert state["b_waited"] is True, "the hot launch must not wait for the tuning pass"
        if expect_crash:
            assert errors and isinstance(errors[0], TypeError)
        else:
            assert errors == []
            assert set(tuner.cache) == {(32,), (64,)}


def test_pre_hook_config_and_unknown_triton_take_the_lock(monkeypatch):
    module = _load_lock_module()
    module.install_autotune_lock()
    seen = []
    bench = lambda fn, quantiles=None, **_: [1.0, 1.0, 1.0]
    tuner = _tuner(Autotuner, bench, pre_hook=lambda nargs: seen.append(dict(nargs)))
    tuner.run(object(), 64)
    seen.clear()
    tuner.run("x0", 64)  # hot key, but the hook needs self.nargs: Triton's run under the lock
    assert seen and seen[-1]["x"] == "x0" and tuner.nargs is None
    # A Triton whose run does not match the mirrored source gets the plain lock everywhere.
    assert module._hot_path_matches(getattr(Autotuner.run, "__wrapped__"))
    assert not module._hot_path_matches(lambda self, *a, **k: None)
