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

"""CPU training on Linux glibc: large buffers freed in one step are reused by the next, not faulted in again."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest


_ROOT = Path(__file__).resolve().parents[1]
_MALLOC_ENV = ("MALLOC_MMAP_MAX_", "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_", "MALLOC_TOP_PAD_",
               "GLIBC_TUNABLES", "LD_PRELOAD", "UNSLOTH_CPU_HEAP_REUSE")
_glibc_linux = pytest.mark.skipif(not sys.platform.startswith("linux") or platform.libc_ver()[0] != "glibc",
                                  reason = "glibc mallopt is Linux glibc only")

# A training step's large buffers in miniature: allocate, write and free 64 MB six times, then check where a 3 GiB block
# comes from. MODE picks the scope: "fit" = process-wide fit_cpu_allocator(), "train" = inside a Trainer.train
# patched by install_cpu_training_defaults, "after" = after that train() returned, "installed" = defaults installed
# but no train() yet. Prints [fitted state, page faults of each round after the first, pages per buffer, GiB the
# heap grew for the 3 GiB block, GiB still kept after freeing it].
_PROBE = """
import json, os, resource, sys, ctypes, torch
from unsloth_zoo.cpu import runtime
from unsloth_zoo.cpu.trainer import install_cpu_training_defaults, _patch_cpu_heap_reuse
libc = ctypes.CDLL("libc.so.6")
libc.sbrk.restype, libc.sbrk.argtypes = ctypes.c_void_p, [ctypes.c_long]
libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
def faults():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_minflt + r.ru_majflt
def measure():
    per_round = []
    for _ in range(6):
        f = faults()
        x = torch.empty(16 * 2**20).fill_(1.0)
        del x
        per_round.append(faults() - f)
    # A freed top of the heap above 2 GiB stays mapped under reuse (no trimming at any size). Untouched, so no
    # pages fault in.
    top = libc.sbrk(0)
    block = libc.malloc(3 * 2**30)
    grew = (libc.sbrk(0) - top) / 2**30
    libc.free(block)
    kept = (libc.sbrk(0) - top) / 2**30
    return [per_round[1:], round(grew, 2), round(kept, 2)]
class Trainer:
    def train(self):
        return measure()
mode = sys.argv[1]
install_cpu_training_defaults()
_patch_cpu_heap_reuse(Trainer)
if mode == "fit":
    state, out = runtime.fit_cpu_allocator(), measure()
elif mode == "train":
    out = Trainer().train()
    state = None
elif mode == "after":
    Trainer().train()
    out = measure()
    state = None
else:
    out = measure()
    state = None
eligible = runtime._heap_reuse_eligible()
print(json.dumps([list(state or ()), eligible[1], out[0], 64 * 2**20 // resource.getpagesize(), out[1], out[2]]))
"""


def _run(code, extra, *args):
    env = {k: v for k, v in os.environ.items() if k not in _MALLOC_ENV}
    env.update(extra)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run([sys.executable, "-c", code, *args], env = env, capture_output = True, text = True, timeout = 600)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _probe(extra, mode = "train"):
    return _run(_PROBE, extra, mode)


@_glibc_linux
@pytest.mark.parametrize("mode", ["train", "fit"])
def test_freed_buffers_are_reused_without_page_faults(mode):
    fitted, eligible, faults, pages, grew, kept = _probe({}, mode)
    assert eligible == "glibc heap reuse", eligible
    if mode == "fit":
        assert fitted == [True, "glibc heap reuse"], fitted
    # Without reuse every round faults in the whole buffer again (~16K pages); with it only a few stray pages.
    # Median, not max: on a multi-node host automatic NUMA balancing unmaps sampled pages, and its hinting faults
    # count as minor faults, so one round can see a burst that has nothing to do with the allocator.
    assert sorted(faults)[len(faults) // 2] < pages // 8, (faults, pages)
    # A 3 GiB block came from the heap (not mmap: the break moved by more than 2 GiB) and freeing it did not trim.
    assert grew > 2 and kept >= grew, (grew, kept)


@_glibc_linux
@pytest.mark.parametrize("mode", ["installed", "after"])
def test_glibc_defaults_outside_train(mode):
    # Installing the CPU defaults (import unsloth on a CPU host) and a finished train() both leave glibc's own
    # behaviour for the rest of the process: a 3 GiB block is mmapped, so the heap does not grow and nothing freed
    # stays resident. Before reuse was scoped, a long-lived process (a pytest worker, a notebook that trains then
    # exports) kept every later peak in a heap that never shrank.
    fitted, eligible, faults, pages, grew, kept = _probe({}, mode)
    assert eligible == "glibc heap reuse", eligible
    assert grew < 1, (mode, grew, kept)


@_glibc_linux
@pytest.mark.parametrize("extra, reason", [
    ({"UNSLOTH_CPU_HEAP_REUSE": "0"}, "UNSLOTH_CPU_HEAP_REUSE=0"),
    ({"MALLOC_MMAP_THRESHOLD_": "131072"}, "glibc malloc tuned by the environment"),
    ({"GLIBC_TUNABLES": "glibc.malloc.trim_threshold=1048576"}, "glibc malloc tuned by the environment"),
])
@pytest.mark.parametrize("mode", ["train", "fit"])
def test_kill_switch_and_user_tuning_keep_glibc_defaults(extra, reason, mode):
    fitted, eligible, faults, pages, grew, kept = _probe(extra, mode)
    assert eligible == reason, eligible
    if mode == "fit":
        assert fitted == [False, reason], fitted
    # glibc's own behaviour: a 3 GiB block is far above its mmap threshold (at most 32 MB), so it is mmapped and the
    # heap does not grow. (Page faults are no signal here: some kernels back large mmaps with huge pages.)
    assert grew < 1, (grew, kept)


# RSS after a scope: a 1 GiB working set touched in many 8 MB buffers inside cpu_heap_reuse() (heap memory, with
# a small live allocation above each buffer, as a training step leaves), freed, then the scope ends.
_RSS_PROBE = """
import json, ctypes
from unsloth_zoo.cpu import runtime
libc = ctypes.CDLL("libc.so.6")
libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
def rss():
    with open("/proc/self/status") as f:
        return next(int(l.split()[1]) // 1024 for l in f if l.startswith("VmRSS"))
base = rss()
pins = []
with runtime.cpu_heap_reuse() as state:
    blocks = []
    for _ in range(128):
        b = libc.malloc(8 * 2**20)
        libc.memset(b, 1, 8 * 2**20)
        blocks.append(b)
        pins.append(libc.malloc(64))
    peak = rss()
    for b in blocks:
        libc.free(b)
    inside = rss()
after = rss()
print(json.dumps([list(state), base, peak, inside, after, runtime._HEAP_REUSE_DEPTH]))
"""


@_glibc_linux
def test_scope_end_returns_freed_heap_to_the_os():
    env = {k: v for k, v in os.environ.items() if k not in _MALLOC_ENV}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run([sys.executable, "-c", _RSS_PROBE], env = env, capture_output = True, text = True, timeout = 600)
    assert out.returncode == 0, out.stderr[-3000:]
    state, base, peak, inside, after, depth = json.loads(out.stdout.strip().splitlines()[-1])
    assert state == [True, "glibc heap reuse"], state
    assert depth == 0
    # Inside the scope the freed 1 GiB stays resident for reuse; the scope end hands it back (malloc_trim), even
    # though small live blocks sit between the freed buffers so the heap top cannot simply be trimmed.
    assert peak - base > 900, (base, peak)
    assert inside - base > 900, (base, inside)
    assert after - base < 100, (base, peak, inside, after)


# Each 8 MB buffer is followed by a live 1 MB pin: sized so it is carved from the heap top, not a free small chunk.
_FREED_AFTER_PROBE = """
import ctypes, gc, json, time
from unsloth_zoo.cpu.trainer import _patch_cpu_heap_reuse
libc = ctypes.CDLL("libc.so.6")
libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
def rss():
    with open("/proc/self/status") as f:
        return next(int(l.split()[1]) // 1024 for l in f if l.startswith("VmRSS"))
class State:
    def __init__(self):
        self.blocks, self.pins = [], []
        for _ in range(128):
            b = libc.malloc(8 * 2**20)
            libc.memset(b, 1, 8 * 2**20)
            self.blocks.append(b)
            p = libc.malloc(2**20)
            libc.memset(p, 1, 2**20)
            self.pins.append(p)
    def __del__(self):
        for b in self.blocks:
            libc.free(b)
class Optimizer:
    pass
class Trainer:
    def train(self):
        self.optimizer = Optimizer()
        self.optimizer.state = State()
_patch_cpu_heap_reuse(Trainer)
base = rss()
trainer = Trainer()
trainer.train()
after_train = rss()
del trainer
gc.collect()
time.sleep(1.0)
print(json.dumps([base, after_train, rss()]))
"""


# Loads after a scope reuse the free chunks it grew (glibc serves them before mmap); the gc callback returns them.
_LATER_ALLOC_PROBE = """
import ctypes, gc, json, time
from unsloth_zoo.cpu import runtime
libc = ctypes.CDLL("libc.so.6")
libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
def rss():
    with open("/proc/self/status") as f:
        return next(int(l.split()[1]) // 1024 for l in f if l.startswith("VmRSS"))
def touch(n):
    out = []
    for _ in range(n):
        b = libc.malloc(8 * 2**20)
        libc.memset(b, 1, 8 * 2**20)
        out.append(b)
    return out
pins = []
with runtime.cpu_heap_reuse():
    blocks = touch(128)
    for b in blocks:
        p = libc.malloc(2**20)
        libc.memset(p, 1, 2**20)
        pins.append(p)
    for b in blocks:
        libc.free(b)
time.sleep(1.2)
base = rss()
blocks = touch(120)
loaded = rss()
for b in blocks:
    libc.free(b)
gc.collect()
time.sleep(1.0)
print(json.dumps([base, loaded, rss()]))
"""


def _run_probe(code, extra, timeout = 600):
    env = {k: v for k, v in os.environ.items() if k not in _MALLOC_ENV and k != "UNSLOTH_CPU_HEAP_TRIM"}
    env.update(extra)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = timeout)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@_glibc_linux
@pytest.mark.parametrize("extra", [{}, {"UNSLOTH_CPU_HEAP_TRIM": "0"}])
def test_later_allocations_in_the_grown_heap_are_returned_after_gc(extra):
    base, loaded, after = _run_probe(_LATER_ALLOC_PROBE, extra)
    assert loaded - base > 800, (base, loaded)
    if extra:
        assert after - base > 800, (base, loaded, after)
    else:
        assert after - base < 150, (base, loaded, after)


def _run_freed_after(extra):
    return _run_probe(_FREED_AFTER_PROBE, extra)


@_glibc_linux
def test_state_kept_after_train_is_returned_when_the_trainer_is_freed():
    base, after_train, after_del = _run_freed_after({})
    assert after_train - base > 1100, (base, after_train)
    assert after_del - base < 300, (base, after_train, after_del)


@_glibc_linux
def test_trim_after_free_opt_out():
    base, after_train, after_del = _run_freed_after({"UNSLOTH_CPU_HEAP_TRIM": "0"})
    assert after_del - base > 1000, (base, after_train, after_del)


def test_no_trim_timer_starts_while_python_shuts_down(monkeypatch):
    from unsloth_zoo.cpu import runtime
    started = []

    class Timer:
        def __init__(self, delay, function):
            pass

        def start(self):
            started.append(1)

    monkeypatch.setattr(runtime.threading, "Timer", Timer)
    monkeypatch.setattr(runtime, "_TRIM_PENDING", False)
    monkeypatch.setattr(runtime.sys, "is_finalizing", lambda: True)
    runtime._schedule_heap_trim()
    assert started == [] and runtime._TRIM_PENDING is False
    monkeypatch.setattr(runtime.sys, "is_finalizing", lambda: False)
    runtime._schedule_heap_trim()
    assert started == [1]


_EXIT_PROBE = """
import gc, json, os, sys, threading
from unsloth_zoo.cpu import runtime
class Timer(threading.Timer):
    def start(self, _write = os.write, _finalizing = sys.is_finalizing):
        if _finalizing(): _write(1, b"TIMER AT EXIT")
        super().start()
runtime.threading.Timer = Timer
with runtime.cpu_heap_reuse() as (engaged, _):
    pass
print(json.dumps([engaged, runtime._gc_trim in gc.callbacks]), flush = True)
"""


@_glibc_linux
def test_process_ends_after_a_heap_reuse_scope():
    # The last gc at shutdown started the timer: Python 3.10 / 3.11 then never ended, 3.12+ refuses the thread.
    assert _run_probe(_EXIT_PROBE, {}, timeout = 120) == [True, True]


def test_trim_waits_for_open_scopes_and_skips_permanent_reuse(monkeypatch):
    from unsloth_zoo.cpu import runtime
    calls = []

    class FakeLibc:
        def mallopt(self, param, value):
            return 1

        def malloc_trim(self, pad):
            calls.append(pad)
            return 1

    monkeypatch.setattr(runtime, "_ALLOCATOR_FITTED", None)
    monkeypatch.setattr(runtime, "_HEAP_REUSE_DEPTH", 0)
    monkeypatch.setattr(runtime, "_heap_reuse_eligible", lambda: (FakeLibc(), "glibc heap reuse"))
    monkeypatch.setattr(runtime, "_GC_TRIM_INSTALLED", True)
    with runtime.cpu_heap_reuse():
        calls.clear()
        runtime._trim_if_idle()
        assert calls == []
    calls.clear()
    runtime._trim_if_idle()
    assert calls == [0]
    monkeypatch.setattr(runtime, "_ALLOCATOR_FITTED", (True, "glibc heap reuse"))
    calls.clear()
    runtime._trim_if_idle()
    assert calls == []


def test_eligibility_is_published_only_when_complete(monkeypatch):
    # Two threads entering their first scope at once: the second waits for the first's probe instead of reading
    # a provisional "not eligible" and running its training outside the reference count.
    import threading
    import time
    from unsloth_zoo.cpu import runtime
    started, results = threading.Event(), []
    probes = []

    def slow_probe():
        probes.append(1)
        started.set()
        time.sleep(0.3)
        return ("libc", "glibc heap reuse")

    monkeypatch.setattr(runtime, "_ALLOCATOR_ELIGIBLE", None)
    monkeypatch.setattr(runtime, "_probe_heap_reuse", slow_probe)
    first = threading.Thread(target = lambda: results.append(runtime._heap_reuse_eligible()))
    first.start()
    started.wait(5)
    results.append(runtime._heap_reuse_eligible())
    first.join(5)
    assert results == [("libc", "glibc heap reuse")] * 2, results
    assert probes == [1]


def test_scopes_nest_and_settings_change_only_at_the_outermost(monkeypatch):
    from unsloth_zoo.cpu import runtime
    calls = []

    class FakeLibc:
        def mallopt(self, param, value):
            calls.append(("mallopt", param, value))
            return 1

        def malloc_trim(self, pad):
            calls.append(("trim", pad))
            return 1

    monkeypatch.setattr(runtime, "_ALLOCATOR_FITTED", None)
    monkeypatch.setattr(runtime, "_HEAP_REUSE_DEPTH", 0)
    monkeypatch.setattr(runtime, "_heap_reuse_eligible", lambda: (FakeLibc(), "glibc heap reuse"))
    monkeypatch.setattr(runtime, "_GC_TRIM_INSTALLED", True)
    with runtime.cpu_heap_reuse() as outer:
        with runtime.cpu_heap_reuse() as inner:
            assert runtime._HEAP_REUSE_DEPTH == 2
        assert ("trim", 0) not in calls
    assert outer == inner == (True, "glibc heap reuse")
    assert calls == [("mallopt", runtime._M_TRIM_THRESHOLD, -1), ("mallopt", runtime._M_MMAP_MAX, 0),
                     ("mallopt", runtime._M_MMAP_MAX, 65536), ("mallopt", runtime._M_TRIM_THRESHOLD, 128 * 1024),
                     ("trim", 0)]
    # An exception in the block still restores glibc's defaults.
    calls.clear()
    with pytest.raises(RuntimeError):
        with runtime.cpu_heap_reuse():
            raise RuntimeError("step failed")
    assert calls[-1] == ("trim", 0) and runtime._HEAP_REUSE_DEPTH == 0
    # After a process-wide fit_cpu_allocator() a scope changes nothing (no restore that would undo it).
    calls.clear()
    assert runtime.fit_cpu_allocator() == (True, "glibc heap reuse")
    calls.clear()
    with runtime.cpu_heap_reuse() as state:
        pass
    assert state == (True, "glibc heap reuse") and calls == []
    # fit_cpu_allocator() while a scope is open (another thread, or the training code itself): the scope's end
    # sees the permanent opt-in and does not restore glibc's defaults under it.
    monkeypatch.setattr(runtime, "_ALLOCATOR_FITTED", None)
    calls.clear()
    with runtime.cpu_heap_reuse():
        assert runtime.fit_cpu_allocator() == (True, "glibc heap reuse")
    assert ("mallopt", runtime._M_MMAP_MAX, 65536) not in calls and ("trim", 0) not in calls, calls
    assert runtime._HEAP_REUSE_DEPTH == 0


def test_other_platforms_and_preloaded_allocators_are_left_alone(monkeypatch):
    from unsloth_zoo.cpu import runtime
    for platform_name, env, reason in (("darwin", {}, "not Linux"), ("win32", {}, "not Linux"),
                                        ("linux", {"LD_PRELOAD": "/usr/lib/libjemalloc.so.2"},
                                         "another allocator is preloaded")):
        monkeypatch.setattr(runtime, "_ALLOCATOR_FITTED", None)
        monkeypatch.setattr(runtime, "_ALLOCATOR_ELIGIBLE", None)
        monkeypatch.setattr(runtime.sys, "platform", platform_name)
        for k in _MALLOC_ENV:
            monkeypatch.delenv(k, raising = False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        assert runtime.fit_cpu_allocator() == (False, reason)
        # Idempotent: the first answer is kept.
        assert runtime.fit_cpu_allocator() == (False, reason)
        with runtime.cpu_heap_reuse() as state:
            assert state == (False, reason)


def test_test_workers_keep_glibc_defaults():
    """tests/conftest.py keeps heap reuse off in the test process: a worker runs every test in one process, and
    with trimming and mmap off it keeps every freed size resident (11.9 GB against 3.5 GB over this suite). The
    tests above engage it in their own subprocesses, which strip the variable."""
    from unsloth_zoo.cpu import runtime
    value = os.environ.get("UNSLOTH_CPU_HEAP_REUSE")
    assert value is not None, "tests/conftest.py must default UNSLOTH_CPU_HEAP_REUSE=0"
    if value.strip() != "0":
        pytest.skip(f"UNSLOTH_CPU_HEAP_REUSE={value} set explicitly for this run")
    fitted = runtime._ALLOCATOR_FITTED
    assert not (fitted and fitted[0]), f"glibc heap reuse engaged in the test process: {fitted}"


# 256 MB of freed blocks below a live one, as the unpacked weights of a rollout: resident MB before, with them, after
# freeing them, after a reading that wants nothing, and after one whose wish does not fit; the rooms; a second wish.
_ROOM_PROBE = """
import json, os, torch
from unsloth_zoo.cpu import runtime
def resident():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGESIZE") >> 20
with runtime.cpu_heap_reuse() as (engaged, _):
    out = [resident()]
    blocks = [torch.ones(8 << 20, dtype = torch.uint8) for _ in range(32)]
    end = torch.ones(1 << 20, dtype = torch.uint8)
    out.append(resident())
    del blocks
    out.append(resident())
    limit = out[1] + 16
    room = lambda: limit - resident()
    rooms = [runtime.room_for(0, room)]
    out.append(resident())
    rooms.append(runtime.room_for(128, room))
    out.append(resident())
    blocks = [torch.ones(8 << 20, dtype = torch.uint8) for _ in range(32)]
    del blocks
    rooms.append(runtime.room_for(128, room))
    runtime.allow_heap_trim()
    rooms.append(runtime.room_for(128, room))
print(json.dumps([engaged, out, rooms]))
"""


@_glibc_linux
def test_the_heap_a_training_run_reuses_counts_as_free_room():
    engaged, (before, full, freed, left, trimmed), rooms = _run(_ROOM_PROBE, {})
    assert engaged and full - before > 240
    assert freed > full - 20 and left > full - 20  # freed blocks stay, and stay while everything fits
    assert trimmed < full - 240
    assert rooms[0] < 40 and rooms[1] > 250
    assert rooms[2] < 40 and rooms[3] > 250  # one trim per rollout or training step
