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

"""CPU training threads on hybrid (P + E) CPUs: only the performance cores, read per OS from mocked topology."""

import struct

import pytest
import torch

from unsloth_zoo.cpu import runtime

_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "UNSLOTH_CPU_THREADS", "UNSLOTH_CPU_HYBRID_THREADS",
               "TORCHELASTIC_RUN_ID", "LOCAL_WORLD_SIZE", "ACCELERATE_MIXED_PRECISION", "MPI_LOCALNRANKS",
               "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE")


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in _THREAD_ENV:  # setenv first so teardown also removes what the fit exports
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(runtime, "_THREADS_FITTED", None)
    yield
    runtime._THREADS_FITTED = None


def _sysfs(tmp_path, cpus, capacity = None, max_freq = None, smt = 1, core = None, atom = None):
    """Fake /sys/devices/system/cpu (+ /sys/devices PMUs); ``smt`` consecutive CPUs share a core."""
    cpu_root, dev_root = tmp_path / "cpu", tmp_path / "devices"
    for cpu in range(cpus):
        base = cpu_root / f"cpu{cpu}"
        (base / "topology").mkdir(parents = True)
        (base / "topology" / "core_id").write_text(f"{cpu // smt}\n")
        (base / "topology" / "physical_package_id").write_text("0\n")
        if capacity is not None:
            (base / "cpu_capacity").write_text(f"{capacity(cpu)}\n")
        if max_freq is not None:
            (base / "cpufreq").mkdir()
            (base / "cpufreq" / "cpuinfo_max_freq").write_text(f"{max_freq(cpu)}\n")
    for name, cpu_list in (("cpu_core", core), ("cpu_atom", atom)):
        if cpu_list is not None:
            (dev_root / name).mkdir(parents = True)
            (dev_root / name / "cpus").write_text(cpu_list + "\n")
    dev_root.mkdir(exist_ok = True)
    return str(cpu_root), str(dev_root)


def _linux(monkeypatch, tmp_path, cpus, machine = "aarch64", allowed = None, **kw):
    cpu_root, dev_root = _sysfs(tmp_path, cpus, **kw)
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(runtime, "_SYSFS_CPU", cpu_root)
    monkeypatch.setattr(runtime, "_SYSFS_DEVICES", dev_root)
    monkeypatch.setattr(runtime.platform, "machine", lambda: machine)
    monkeypatch.setattr(runtime, "_process_affinity", lambda: set(range(cpus) if allowed is None else allowed))
    return runtime.cpu_performance_cores()


# Linux

def test_linux_cpu_capacity_big_little(monkeypatch, tmp_path):
    # GB10 / N1X layout: 10 Cortex-X925 + 10 Cortex-A725
    assert _linux(monkeypatch, tmp_path, 20, capacity = lambda c: 1024 if c < 10 else 600) == 10


def test_linux_cpu_capacity_prime_big_little(monkeypatch, tmp_path):
    # 1 prime + 3 big are one fast tier (>= 0.8 of the top); 4 little are not
    caps = [1024, 900, 900, 900, 400, 400, 400, 400]
    assert _linux(monkeypatch, tmp_path, 8, capacity = lambda c: caps[c]) == 4


def test_linux_uniform_capacity_is_not_hybrid(monkeypatch, tmp_path):
    assert _linux(monkeypatch, tmp_path, 64, capacity = lambda c: 1024) is None


def test_linux_capacity_within_ratio_is_not_hybrid(monkeypatch, tmp_path):
    # Snapdragon X Elite style: identical cores, one cluster boosts higher
    assert _linux(monkeypatch, tmp_path, 12, capacity = lambda c: 1024 if c < 4 else 870) is None


def test_linux_intel_hybrid_pmu_counts_physical_p_cores(monkeypatch, tmp_path):
    # i9-12900K: 8 P cores with SMT (CPUs 0-15) + 8 E cores (16-23)
    def topo(c):
        return c // 2 if c < 16 else c - 8
    cpu_root, dev_root = _sysfs(tmp_path, 24, core = "0-15", atom = "16-23")
    for c in range(24):
        (tmp_path / "cpu" / f"cpu{c}" / "topology" / "core_id").write_text(f"{topo(c)}\n")
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(runtime, "_SYSFS_CPU", cpu_root)
    monkeypatch.setattr(runtime, "_SYSFS_DEVICES", dev_root)
    monkeypatch.setattr(runtime.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(runtime, "_process_affinity", lambda: set(range(24)))
    assert runtime.cpu_performance_cores() is None  # x86: off by default
    monkeypatch.setenv("UNSLOTH_CPU_HYBRID_THREADS", "1")
    assert runtime.cpu_performance_cores() == 8


def test_linux_intel_hybrid_masked_to_one_class(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_CPU_HYBRID_THREADS", "1")
    # taskset onto the P cores only, or onto the E cores only: nothing to drop, keep the current fit
    assert _linux(monkeypatch, tmp_path, 24, machine = "x86_64", core = "0-15", atom = "16-23",
                  allowed = range(16)) is None
    assert _linux(monkeypatch, tmp_path / "e", 24, machine = "x86_64", core = "0-15", atom = "16-23",
                  allowed = range(16, 24)) is None


def test_linux_affinity_limits_the_fast_cores(monkeypatch, tmp_path):
    allowed = list(range(6)) + list(range(10, 20))
    assert _linux(monkeypatch, tmp_path, 20, capacity = lambda c: 1024 if c < 10 else 600, allowed = allowed) == 6


def test_linux_max_freq_tiers_on_arm(monkeypatch, tmp_path):
    freq = lambda c: 3900000 if c < 10 else 2808000  # noqa: E731
    assert _linux(monkeypatch, tmp_path, 20, max_freq = freq) == 10


def test_linux_max_freq_tiers_ignored_on_x86(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_CPU_HYBRID_THREADS", "1")
    # Turbo Boost Max 3.0 favoured cores read higher on a one-class part
    freq = lambda c: 5800000 if c < 2 else 4400000  # noqa: E731
    assert _linux(monkeypatch, tmp_path, 24, machine = "x86_64", max_freq = freq) is None


def test_linux_unknown_topology_is_not_hybrid(monkeypatch, tmp_path):
    assert _linux(monkeypatch, tmp_path, 16) is None


def test_parse_cpu_list():
    assert runtime._parse_cpu_list("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert runtime._parse_cpu_list("garbage") == set()


# Windows

def _core_record(efficiency_class, smt = False):
    """SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX for RelationProcessorCore with one GROUP_AFFINITY (48 bytes)."""
    body = struct.pack("<BB20sH", 1 if smt else 0, efficiency_class, b"\0" * 20, 1)
    group = struct.pack("<QH6x", 0b11 if smt else 0b1, 0)
    record = body + group
    return struct.pack("<II", runtime._RELATION_PROCESSOR_CORE, 8 + len(record)) + record


def test_windows_record_parse():
    buf = b"".join(_core_record(0) for _ in range(10)) + b"".join(_core_record(1) for _ in range(10))
    assert len(_core_record(0)) == 48
    assert runtime._parse_windows_core_classes(buf) == [0] * 10 + [1] * 10
    assert runtime._parse_windows_core_classes(b"") is None
    assert runtime._parse_windows_core_classes(struct.pack("<II", 0, 0) + b"\0" * 8) is None


@pytest.mark.parametrize("classes, expected", [
    ([0] * 10 + [1] * 10, 10),        # Windows on Arm, RTX Spark N1X: 10 + 10
    ([1] * 4 + [0] * 4, 4),           # 4 big + 4 little
    ([2] * 6 + [1] * 8 + [0] * 2, 6), # three classes
    ([0] * 16, None),                 # one class
    ([1] * 2 + [0] * 8, None),        # 2 fast cores: below the minimum, every core stays
    (None, None),                     # API unavailable
])
def test_windows_efficiency_classes(monkeypatch, classes, expected):
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(runtime, "_windows_core_classes", lambda: classes)
    assert runtime.cpu_performance_cores() == expected


@pytest.mark.parametrize("env, expected", [(None, None), ("1", 8), ("0", None)])
def test_windows_x86_hybrid_opt_in_only(monkeypatch, env, expected):
    # i9-13900K / 13900KS: 8 P + 16 E
    if env is not None:
        monkeypatch.setenv("UNSLOTH_CPU_HYBRID_THREADS", env)
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(runtime, "_windows_core_classes", lambda: [1] * 8 + [0] * 16)
    assert runtime.cpu_performance_cores() == expected


def test_windows_api_error_is_not_hybrid(monkeypatch):
    def boom():
        raise OSError("no kernel32")
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(runtime, "_windows_core_classes", boom)
    assert runtime.cpu_performance_cores() is None


# macOS

@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
@pytest.mark.parametrize("sysctl, expected", [
    ({"hw.nperflevels": 2, "hw.perflevel0.physicalcpu": 6}, 6),    # M5 Max: 6 + 12
    ({"hw.nperflevels": 2, "hw.perflevel0.physicalcpu": 12}, 12),  # M4 Max: 12 + 4
    ({"hw.nperflevels": 1, "hw.perflevel0.physicalcpu": 8}, None), # one level (VM)
    ({}, None),
])
def test_macos_perflevel0(monkeypatch, sysctl, expected, machine):
    monkeypatch.setattr(runtime.sys, "platform", "darwin")
    monkeypatch.setattr(runtime.platform, "machine", lambda: machine)  # Rosetta python reports x86_64
    monkeypatch.setattr(runtime, "_darwin_sysctl_int", lambda name: sysctl.get(name))
    assert runtime.cpu_performance_cores() == expected


def test_kill_switch(monkeypatch):
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(runtime, "_windows_core_classes", lambda: [0] * 10 + [1] * 10)
    assert runtime.cpu_performance_cores() == 10
    for off in ("0", "false", "off"):
        monkeypatch.setenv("UNSLOTH_CPU_HYBRID_THREADS", off)
        assert runtime.cpu_performance_cores() is None


# The fit

def _fit(monkeypatch, platform, start, performance, cores = None, env = None, quota = None):
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(runtime.sys, "platform", platform)
    monkeypatch.setattr(runtime, "cpu_compute_cores", lambda: cores)
    monkeypatch.setattr(runtime, "_cgroup_cpu_limit", lambda *a, **k: quota)
    monkeypatch.setattr(runtime, "_binding_narrowed_default", lambda current: False)
    monkeypatch.setattr(runtime, "cpu_performance_cores",
                        lambda: None if not runtime._hybrid_threads_enabled() else performance)
    threads = [start]
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads[0])
    monkeypatch.setattr(torch, "set_num_threads", lambda n: threads.__setitem__(0, n))
    fitted = runtime.fit_cpu_threads()
    assert fitted[0] == threads[0]
    return fitted


def test_fit_windows_hybrid_uses_performance_cores(monkeypatch, capsys):
    threads, reason = _fit(monkeypatch, "win32", 20, 10)
    assert (threads, reason) == (10, "performance cores of a hybrid CPU")
    assert "UNSLOTH_CPU_HYBRID_THREADS=0" in capsys.readouterr().out


def test_fit_windows_non_hybrid_unchanged(monkeypatch):
    assert _fit(monkeypatch, "win32", 20, None) == (20, "default")


def test_fit_macos_already_on_performance_cores(monkeypatch):
    assert _fit(monkeypatch, "darwin", 6, 6) == (6, "default")


def test_fit_linux_hybrid(monkeypatch):
    assert _fit(monkeypatch, "linux", 16, 8, cores = 16) == (8, "performance cores of a hybrid CPU")


@pytest.mark.parametrize("start, cores, expected", [
    (48, 48, (16, "physical cores, capped at 16")),
    (8, 8, (8, "default")),
    (16, 8, (8, "physical cores")),  # SMT host
])
def test_fit_linux_non_hybrid_unchanged(monkeypatch, start, cores, expected):
    assert _fit(monkeypatch, "linux", start, None, cores = cores) == expected


def test_fit_linux_quota_below_performance_cores(monkeypatch):
    assert _fit(monkeypatch, "linux", 20, 10, cores = 4, quota = 4) == (4, "cgroup CPU quota")


def test_fit_hybrid_split_across_local_ranks(monkeypatch):
    threads, reason = _fit(monkeypatch, "win32", 20, 10, env = {"LOCAL_WORLD_SIZE": "2"})
    assert threads == 5 and reason.startswith("performance cores of a hybrid CPU / 2 local ranks")


def test_fit_hybrid_never_raises_a_smaller_pool(monkeypatch):
    assert _fit(monkeypatch, "win32", 4, 10) == (4, "default")


@pytest.mark.parametrize("env, expected", [
    ({"UNSLOTH_CPU_HYBRID_THREADS": "0"}, (20, "default")),
    ({"UNSLOTH_CPU_THREADS": "20"}, (20, "UNSLOTH_CPU_THREADS")),
    ({"UNSLOTH_CPU_THREADS": "3"}, (3, "UNSLOTH_CPU_THREADS")),
    ({"OMP_NUM_THREADS": "20"}, (20, "OMP_NUM_THREADS / MKL_NUM_THREADS")),
    ({"MKL_NUM_THREADS": "20"}, (20, "OMP_NUM_THREADS / MKL_NUM_THREADS")),
])
def test_fit_hybrid_respects_user_settings(monkeypatch, env, expected):
    assert _fit(monkeypatch, "win32", 20, 10, env = env) == expected


@pytest.mark.parametrize("env, expected", [
    (None, (16, "physical cores, capped at 16")),  # same as before hybrid detection
    ("1", (8, "performance cores of a hybrid CPU")),
])
def test_fit_linux_x86_hybrid_keeps_physical_cores(monkeypatch, tmp_path, env, expected):
    # i9-13900KS: 8 P cores with SMT (CPUs 0-15) + 16 E cores (16-31) = 24 physical cores, torch's default
    cpu_root, dev_root = _sysfs(tmp_path, 32, core = "0-15", atom = "16-31")
    for c in range(32):
        (tmp_path / "cpu" / f"cpu{c}" / "topology" / "core_id").write_text(f"{c // 2 if c < 16 else c - 8}\n")
    if env is not None:
        monkeypatch.setenv("UNSLOTH_CPU_HYBRID_THREADS", env)
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(runtime, "_SYSFS_CPU", cpu_root)
    monkeypatch.setattr(runtime, "_SYSFS_DEVICES", dev_root)
    monkeypatch.setattr(runtime.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(runtime, "_process_affinity", lambda: set(range(32)))
    monkeypatch.setattr(runtime, "cpu_compute_cores", lambda: 24)
    monkeypatch.setattr(runtime, "_cgroup_cpu_limit", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "_binding_narrowed_default", lambda current: False)
    threads = [24]
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads[0])
    monkeypatch.setattr(torch, "set_num_threads", lambda n: threads.__setitem__(0, n))
    assert runtime.fit_cpu_threads() == expected
    assert threads[0] == expected[0]


@pytest.mark.parametrize("machine, expected", [
    ("AMD64", (24, "default")),  # i9-13900KS keeps torch's 24 physical cores
    ("ARM64", (8, "performance cores of a hybrid CPU")),
])
def test_fit_windows_hybrid_by_architecture(monkeypatch, machine, expected):
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime.platform, "machine", lambda: machine)
    monkeypatch.setattr(runtime, "_windows_core_classes", lambda: [1] * 8 + [0] * 16)
    threads = [24]
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads[0])
    monkeypatch.setattr(torch, "set_num_threads", lambda n: threads.__setitem__(0, n))
    assert runtime.fit_cpu_threads() == expected


def test_native_topology_read():
    # Real OS call on whatever runner this is: no mocks
    import sys
    if sys.platform == "win32":
        classes = runtime._windows_core_classes()
        assert classes and all(isinstance(c, int) for c in classes)
        assert len(classes) <= (__import__("os").cpu_count() or 1)
    elif sys.platform == "darwin":
        assert (runtime._darwin_sysctl_int("hw.physicalcpu") or 0) > 0
    assert runtime.cpu_performance_cores() is None or runtime.cpu_performance_cores() >= runtime._MIN_FAST_CORES
