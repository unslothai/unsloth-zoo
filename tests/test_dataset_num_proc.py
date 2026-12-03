# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tests unsloth_zoo.dataset_num_proc, loaded straight off disk since it is stdlib-only, so assertions hold on hosts whose torch cannot import."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

try:
    # multiprocess reads sys.platform at import time, so a first import under the dnp spoof would hand a Windows runner POSIX fork contexts.
    import multiprocess  # noqa: F401
except ImportError:
    pass


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "unsloth_zoo" / "dataset_num_proc.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "unsloth_zoo_dataset_num_proc_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dnp(monkeypatch):
    module = _load_module()
    module.reset_warning_state()
    monkeypatch.delenv(module.NUM_PROC_ENV_VAR, raising = False)
    # A launcher's rank count splits the budget; tests that want one set it themselves.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    # macOS is refused by policy whatever the start method says; platform tests re-pin it.
    monkeypatch.setattr(module.sys, "platform", "linux")
    # Pin the memory ceiling at its two sources, not the reader, so memory tests can win; unpinned, get_dataset_num_proc(6) == 6 returns 4 in a container.
    try:
        import psutil
        monkeypatch.setattr(
            psutil, "virtual_memory", lambda: type("m", (), {"available": 1024 * 1024**3})()
        )
    except ImportError:
        pass
    # Point the cgroup reader at a nonexistent path rather than stubbing it, so reader tests win.
    monkeypatch.setattr(module, "CGROUP_ROOT", "/nonexistent-cgroup-root-for-tests")
    # hf_xet_tuning readers are neutralised by name even if the import fails; an older zoo has no CGROUP_ROOT to pin and
    # would read the runner's real cgroup; reader tests install their own module.
    try:
        from unsloth_zoo import hf_xet_tuning
    except Exception:
        # __init__ can raise after importing hf_xet_tuning, which stays cached in sys.modules.
        hf_xet_tuning = sys.modules.get("unsloth_zoo.hf_xet_tuning")
    if hf_xet_tuning is not None:
        for name, neutral in (
            ("CGROUP_ROOT", Path("/nonexistent-cgroup-root-for-tests")),
            ("_cgroup_v2_dirs", lambda: []),
            ("_cgroup_v1_dirs", lambda controller: []),
            ("cgroup_memory_limit", lambda: None),
            ("cgroup_cpu_limit", lambda: None),
        ):
            monkeypatch.setattr(hf_xet_tuning, name, neutral, raising = False)
    return module


def _force_start_method(monkeypatch, dnp, method):
    monkeypatch.setattr(dnp, "multiprocessing_start_method", lambda: method)


def _force_cpus(monkeypatch, dnp, count):
    """Patches _usable_cpus, since psutil alone is not enough: the auto count is the smallest of host CPUs, affinity mask and any cgroup quota."""
    monkeypatch.setattr(dnp, "_usable_cpus", lambda: count)


# ---------- start-method veto ----------


@pytest.mark.parametrize("method", ["spawn", "forkserver", None])
def test_non_fork_start_method_disables_multiprocessing(monkeypatch, dnp, method):
    # Non-fork children would re-import the dynamically generated trainer module, which has no importable name, so workers cannot run.
    _force_start_method(monkeypatch, dnp, method)
    assert dnp.get_dataset_num_proc(8) is None
    assert dnp.get_dataset_num_proc(None) is None


def test_non_fork_start_method_warns_once(monkeypatch, dnp, capsys):
    # Regression for eeffa4c065: an explicit value used to sail through the guard.
    _force_start_method(monkeypatch, dnp, "spawn")
    dnp.get_dataset_num_proc(8)
    dnp.get_dataset_num_proc(8)
    out = capsys.readouterr().out
    assert out.count("uses the 'spawn' start method") == 1
    assert "dataset_num_proc = 8" in out


def test_fork_start_method_honours_explicit_value(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    assert dnp.get_dataset_num_proc(6) == 6


# ---------- live offload_layers veto ----------


def _fake_block_swap(monkeypatch, active):
    import types
    fake = types.ModuleType("unsloth_zoo.block_swap")
    if isinstance(active, BaseException):
        def probe():
            raise active
    else:
        def probe():
            return active
    fake.offload_active = probe
    monkeypatch.setitem(sys.modules, "unsloth_zoo.block_swap", fake)


@pytest.mark.parametrize("desired", [None, 6])
def test_live_offload_keeps_map_in_process(monkeypatch, dnp, desired):
    # A page-locked host tier is copied into each forked worker at fork time: 6 workers stalled map at 0 rows.
    _force_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 12)
    _fake_block_swap(monkeypatch, True)
    assert dnp.get_dataset_num_proc(desired) is None
    # The config layer too: a 1 there would still be a Pool(1) fork in TRL's other trainers.
    assert dnp.get_dataset_num_proc(desired, serial_as_none = False) is None


def test_live_offload_veto_warns_once_for_an_explicit_count(monkeypatch, dnp, capsys):
    _force_start_method(monkeypatch, dnp, "fork")
    _fake_block_swap(monkeypatch, True)
    dnp.get_dataset_num_proc(6)
    dnp.get_dataset_num_proc(6)
    out = capsys.readouterr().out
    assert out.count("offload_layers holds model layers page-locked") == 1


@pytest.mark.parametrize("raw, expected", [("6", 6), ("0", None)])
def test_env_override_beats_live_offload_veto(monkeypatch, dnp, raw, expected):
    _force_start_method(monkeypatch, dnp, "fork")
    _fake_block_swap(monkeypatch, True)
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, raw)
    assert dnp.get_dataset_num_proc(None) == expected


@pytest.mark.parametrize("active", [False, RuntimeError("probe failed")])
def test_no_live_offload_keeps_workers(monkeypatch, dnp, active):
    _force_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 12)
    _fake_block_swap(monkeypatch, active)
    assert dnp.get_dataset_num_proc(6) == 6


def test_block_swap_not_loaded_keeps_workers(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    monkeypatch.delitem(sys.modules, "unsloth_zoo.block_swap", raising = False)
    assert dnp.get_dataset_num_proc(6) == 6


# ---------- the 1 -> None normalisation ----------


@pytest.mark.parametrize("value", [1, 0, -4])
def test_non_positive_and_one_normalise_to_none(monkeypatch, dnp, value):
    # `1` is a trap: callers mean "serial", datasets >= 4.0 gives a Pool(1).
    _force_start_method(monkeypatch, dnp, "fork")
    assert dnp.get_dataset_num_proc(value) is None


def test_serial_as_none_false_preserves_an_explicit_one(monkeypatch, dnp):
    """The config layer must keep an explicit 1: sft_prepare_dataset reads a config None as auto-size, so writing None back would inflate it."""
    _force_start_method(monkeypatch, dnp, "fork")
    assert dnp.get_dataset_num_proc(1, serial_as_none = False) == 1
    # 0 and negatives still mean "not parallel", so they land on the config serial sentinel (1).
    assert dnp.get_dataset_num_proc(0, serial_as_none = False) == 1
    assert dnp.get_dataset_num_proc(-4, serial_as_none = False) == 1


def test_config_layer_never_returns_none_while_forking_is_available(monkeypatch, dnp):
    """On a fork host no config path may return None, since downstream None means auto-size and would re-inflate the worker count."""
    psutil = pytest.importorskip("psutil")
    _force_cpus(monkeypatch, dnp, 64)

    _force_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: type("m", (), {"available": 1 * 1024**3})()
    )
    assert dnp.get_dataset_num_proc(16, serial_as_none = False) == 1
    assert dnp.get_dataset_num_proc(None, serial_as_none = False) == 1


@pytest.mark.parametrize("method", ["spawn", "forkserver", None])
@pytest.mark.parametrize("desired", [None, 1, 16])
def test_config_layer_is_none_not_one_on_a_non_fork_start_method(monkeypatch, dnp, method, desired):
    """Sentinel 1 reached unpatched TRL map sites and built a spawn Pool(1) that re-imports __main__
    (issues 3211 and 3397); None is safe as auto-sizers also veto non-fork methods."""
    _force_start_method(monkeypatch, dnp, method)
    assert dnp.get_dataset_num_proc(desired, serial_as_none = False) is None


def test_config_layer_env_forced_serial_is_none_on_a_non_fork_start_method(monkeypatch, dnp):
    """UNSLOTH_DATASET_NUM_PROC=0 must not build a Pool(1) either."""
    _force_start_method(monkeypatch, dnp, "spawn")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "0")
    assert dnp.get_dataset_num_proc(None, serial_as_none = False) is None


def test_layering_config_then_map_site_is_correct(monkeypatch, dnp):
    """Composing the two layers must preserve each intent."""
    _force_start_method(monkeypatch, dnp, "fork")
    psutil = pytest.importorskip("psutil")
    _force_cpus(monkeypatch, dnp, 32)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("m", (), {"available": 256 * 1024**3})(),
    )
    cfg = lambda v: dnp.get_dataset_num_proc(v, serial_as_none = False)  # noqa: E731
    site = dnp.get_dataset_num_proc

    assert site(cfg(1)) is None
    assert site(cfg(6)) == 6
    assert cfg(None) == dnp.AUTO_NUM_PROC_CAP
    assert site(cfg(None)) == dnp.AUTO_NUM_PROC_CAP


def test_low_memory_auto_path_returns_none_not_one(monkeypatch, dnp):
    # The old heuristic returned 1 here, which still forked a Pool(1).
    _force_start_method(monkeypatch, dnp, "fork")
    psutil = pytest.importorskip("psutil")
    _force_cpus(monkeypatch, dnp, 32)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("m", (), {"available": 1 * 1024**3})(),
    )
    assert dnp.get_dataset_num_proc(None) is None


# ---------- auto sizing ----------


def test_auto_value_is_capped(monkeypatch, dnp):
    # Was min(max(cpu_count + 4, 2), 64) -- up to 64 forked workers.
    _force_start_method(monkeypatch, dnp, "fork")
    psutil = pytest.importorskip("psutil")
    _force_cpus(monkeypatch, dnp, 128)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("m", (), {"available": 512 * 1024**3})(),
    )
    assert dnp.get_dataset_num_proc(None) == dnp.AUTO_NUM_PROC_CAP
    assert dnp.AUTO_NUM_PROC_CAP < 64


def test_auto_value_clamped_by_available_memory(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    psutil = pytest.importorskip("psutil")
    _force_cpus(monkeypatch, dnp, 64)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("m", (), {"available": 10 * 1024**3})(),
    )
    # 10 GB free, half of it budgeted, ~1 GB per worker -> 5.
    assert dnp.get_dataset_num_proc(None) == 5


def test_explicit_value_is_clamped_by_memory(monkeypatch, dnp, capsys):
    """Explicit counts must be memory-clamped too (issue 2693): Studio passes max(1, cpu_count // 4), and the heuristic capped only the auto path."""
    _force_start_method(monkeypatch, dnp, "fork")
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("m", (), {"available": 16 * 1024**3})(),
    )
    assert dnp.get_dataset_num_proc(48) == 8
    assert "reducing dataset_num_proc 48 -> 8" in capsys.readouterr().out


def _free_memory(monkeypatch, gb):
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("m", (), {"available": gb * 1024**3})())


def test_co_located_ranks_split_the_auto_budget(monkeypatch, dnp):
    """torchrun ranks size their pools from the same free RAM and CPUs, and map in-memory splits at the same time."""
    _force_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 64)
    _free_memory(monkeypatch, 64)
    assert dnp.get_dataset_num_proc(None) == dnp.AUTO_NUM_PROC_CAP
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("WORLD_SIZE", "8")
    per_rank = dnp.get_dataset_num_proc(None)
    # 8 ranks x 8 workers x 1 GB was all 64 GB free, twice the 50% budget; each rank now gets its share.
    assert per_rank == 4
    assert per_rank * 8 * dnp.WORKER_MEMORY_BUDGET_GB <= 64 * dnp.MEMORY_BUDGET_FRACTION


def test_co_located_ranks_split_the_cpus(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 16)
    _free_memory(monkeypatch, 1024)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert dnp.get_dataset_num_proc(None) == 2
    # One CPU per rank: workers would only contend for it.
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "16")
    assert dnp.get_dataset_num_proc(None) is None
    assert dnp.get_dataset_num_proc(None, serial_as_none = False) == 1


def test_co_located_ranks_clamp_an_explicit_count_by_their_memory_share(monkeypatch, dnp, capsys):
    _force_start_method(monkeypatch, dnp, "fork")
    _free_memory(monkeypatch, 64)
    assert dnp.get_dataset_num_proc(16) == 16
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert dnp.get_dataset_num_proc(16) == 4
    assert "reducing dataset_num_proc 16 -> 4" in capsys.readouterr().out


def test_local_world_size_wins_over_world_size(monkeypatch, dnp):
    monkeypatch.setenv("WORLD_SIZE", "16")
    assert dnp._ranks_on_this_host() == 16
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert dnp._ranks_on_this_host() == 2
    for raw in ("", "x", "0", "-3"):
        monkeypatch.setenv("LOCAL_WORLD_SIZE", raw)
        monkeypatch.delenv("WORLD_SIZE", raising = False)
        assert dnp._ranks_on_this_host() == 1


def test_env_override_is_not_split_across_ranks(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    _free_memory(monkeypatch, 64)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "12")
    assert dnp.get_dataset_num_proc(None) == 12


def test_explicit_value_is_not_capped_by_the_auto_cap(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("m", (), {"available": 512 * 1024**3})(),
    )
    assert dnp.get_dataset_num_proc(32) == 32
    assert 32 > dnp.AUTO_NUM_PROC_CAP


def test_memory_clamp_is_skipped_without_psutil(monkeypatch, dnp):
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: None)
    _force_start_method(monkeypatch, dnp, "fork")
    assert dnp.get_dataset_num_proc(32) == 32


def test_bool_is_not_treated_as_an_int(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    psutil = pytest.importorskip("psutil")
    _force_cpus(monkeypatch, dnp, 8)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: type("m", (), {"available": 64 * 1024**3})(),
    )
    assert dnp.get_dataset_num_proc(True) == 4


# ---------- environment escape hatch ----------


def test_env_override_beats_start_method_veto(monkeypatch, dnp):
    # A user who knows their workload is fork-safe is never downgraded.
    _force_start_method(monkeypatch, dnp, "spawn")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "24")
    assert dnp.get_dataset_num_proc(None) == 24


# "1" belongs here as much as "0": datasets >= 4.1 turns it into a Pool(1).
@pytest.mark.parametrize("raw", ["0", "none", "None", "false", "", "1"])
def test_env_override_can_force_in_process(monkeypatch, dnp, raw):
    _force_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, raw)
    assert dnp.get_dataset_num_proc(16) is None


@pytest.mark.parametrize("raw", ["0", "none", "None", "false", "", "1"])
def test_env_override_in_process_is_encoded_for_the_config_layer(monkeypatch, dnp, raw):
    # Regression: the override returned before _serial(), writing None ("auto-size me") into the config.
    _force_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, raw)
    assert dnp.get_dataset_num_proc(16, serial_as_none = False) == 1


def test_env_override_is_uncapped(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "100")
    assert dnp.get_dataset_num_proc(None) == 100
    # Pin the clamp too: the fixture otherwise leaves room for 512 workers.
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 2)
    assert dnp.get_dataset_num_proc(None) == 100
    assert dnp.get_dataset_num_proc(4) == 100


def test_invalid_env_override_is_ignored_with_a_warning(monkeypatch, dnp, capsys):
    _force_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "banana")
    assert dnp.get_dataset_num_proc(4) == 4
    assert "is not an integer" in capsys.readouterr().out


# ---------- start-method probing must not mutate global state ----------


def test_start_method_probe_prefers_multiprocess_and_has_no_side_effects(dnp):
    """datasets imports Pool from multiprocess, so multiprocess decides how map() spawns; the probe must not pin the context or set_start_method() later raises."""
    multiprocess = pytest.importorskip("multiprocess")
    import multiprocessing

    before_mp = multiprocess.get_start_method(allow_none = True)
    before_std = multiprocessing.get_start_method(allow_none = True)

    method = dnp.multiprocessing_start_method()

    # The private default-context chain has answered "fork" on Windows, which offers only spawn.
    assert method in multiprocess.get_all_start_methods()
    assert multiprocess.get_start_method(allow_none = True) == before_mp
    assert multiprocessing.get_start_method(allow_none = True) == before_std


def test_start_method_probe_reports_an_explicit_setting(monkeypatch, dnp):
    import sys as _sys
    import types

    fake = types.ModuleType("multiprocess")
    fake.get_start_method = lambda allow_none = False: "forkserver"
    fake.get_all_start_methods = lambda: ["fork", "spawn", "forkserver"]
    monkeypatch.setitem(_sys.modules, "multiprocess", fake)
    assert dnp.multiprocessing_start_method() == "forkserver"


def _fake_multiprocess(listed, default_name):
    """A multiprocess stand-in with nothing pinned yet."""
    import types

    fake = types.ModuleType("multiprocess")
    fake.get_start_method = lambda allow_none = False: None
    fake.get_all_start_methods = lambda: list(listed)
    if default_name is not None:
        context = types.ModuleType("multiprocess.context")
        context._default_context = types.SimpleNamespace(
            _default_context = types.SimpleNamespace(_name = default_name),
            _actual_context = None,
        )
        fake.context = context
    return fake


def test_start_method_probe_prefers_the_real_default_over_list_order(monkeypatch, dnp):
    """On macOS multiprocess lists spawn first but its default context is fork, so the probe must trust the default, since Dataset.map forks."""
    import sys as _sys

    darwin_order = ["spawn", "fork", "forkserver"]
    fake = _fake_multiprocess(darwin_order, "fork")
    monkeypatch.setitem(_sys.modules, "multiprocess", fake)
    assert dnp.multiprocessing_start_method() == "fork"


def test_macos_stays_in_process_even_though_multiprocess_forks(monkeypatch, dnp, capsys):
    """macOS spawn since CPython 3.8 (bpo-33725): fork can crash with Torch and threaded BLAS."""
    _force_start_method(monkeypatch, dnp, "fork")
    # Pin memory so the contrast is about policy, not the runner's free RAM.
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 1000)
    monkeypatch.setattr(dnp.sys, "platform", "darwin")

    # None -- not 1 -- at the config layer too, so no Pool is built either way.
    assert dnp.get_dataset_num_proc(8) is None
    assert dnp.get_dataset_num_proc(8, serial_as_none = False) is None
    assert dnp.get_dataset_num_proc(None) is None
    assert "macOS" in capsys.readouterr().out

    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "4")
    assert dnp.get_dataset_num_proc(8) == 4
    monkeypatch.delenv(dnp.NUM_PROC_ENV_VAR)
    monkeypatch.setattr(dnp.sys, "platform", "linux")
    assert dnp.get_dataset_num_proc(8) == 8


def test_start_method_probe_falls_back_to_list_order(monkeypatch, dnp):
    """The default context is private, so an unreadable one must not raise."""
    import sys as _sys

    fake = _fake_multiprocess(["spawn", "fork"], None)
    monkeypatch.setitem(_sys.modules, "multiprocess", fake)
    assert dnp.multiprocessing_start_method() == "spawn"


def test_start_method_probe_matches_the_pool_multiprocess_would_build(dnp):
    """The probe must agree with multiprocess's own default on this host."""
    multiprocess = pytest.importorskip("multiprocess")
    if multiprocess.get_start_method(allow_none = True) is not None:
        pytest.skip("a start method is already pinned in this process")
    assert (
        dnp.multiprocessing_start_method()
        == multiprocess.context._default_context._default_context._name
    )


# ---------- worker-death diagnostics ----------


_DATASETS_MESSAGE = (
    "One of the subprocesses has abruptly died during map operation."
    "To debug the error, disable multiprocessing."
)


def test_worker_death_is_reraised_with_context(dnp):
    # datasets discards the child's exit status, so its message cannot name an OOM kill.
    with pytest.raises(RuntimeError) as caught:
        with dnp.map_failure_diagnostics(8):
            raise RuntimeError(_DATASETS_MESSAGE)

    message = str(caught.value)
    assert "dataset_num_proc = 8" in message
    assert "8 workers" in message
    assert "8GB" in message, "should estimate what those workers cost"
    assert dnp.NUM_PROC_ENV_VAR in message, "must name the escape hatch"
    assert "out-of-memory" in message
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert _DATASETS_MESSAGE in str(caught.value.__cause__)


def test_worker_death_diagnostics_handles_in_process_runs(dnp):
    # num_proc=None still reaches the wrapper; it must not divide by a None.
    with pytest.raises(RuntimeError) as caught:
        with dnp.map_failure_diagnostics(None):
            raise RuntimeError(_DATASETS_MESSAGE)
    assert "dataset_num_proc = None" in str(caught.value)
    assert "1 worker," in str(caught.value)


def test_unrelated_errors_pass_through_untouched(dnp):
    original = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError) as caught:
        with dnp.map_failure_diagnostics(4):
            raise original
    assert caught.value is original

    key = KeyError("text")
    with pytest.raises(KeyError) as caught_key:
        with dnp.map_failure_diagnostics(4):
            raise key
    assert caught_key.value is key

    # This one carries the dead-worker text, so a widened `except` would rewrite it.
    lookalike = ValueError(
        "One of the subprocesses has abruptly died during map operation."
    )
    with pytest.raises(ValueError) as caught_other:
        with dnp.map_failure_diagnostics(4):
            raise lookalike
    assert caught_other.value is lookalike


def test_successful_map_is_not_disturbed(dnp):
    with dnp.map_failure_diagnostics(4):
        result = "tokenized"
    assert result == "tokenized"


def test_the_recovery_advice_does_not_promise_more_than_it_delivers(dnp):
    """UNSLOTH_DATASET_NUM_PROC=0 is not in-process on every install: on fork, train_on_responses_only passes 1 above
    the Zoo threshold, which this release reads as in-process but an older Zoo turns into Pool(1)."""
    with pytest.raises(RuntimeError) as excinfo:
        with dnp.map_failure_diagnostics(8):
            raise RuntimeError("One of the subprocesses has abruptly died during map operation.")
    message = str(excinfo.value)
    assert f"{dnp.NUM_PROC_ENV_VAR}=0" in message
    assert "single worker" in message, "the exception to in-process has to be stated"
    assert "train_on_responses_only" in message, "and which path it applies to"
    assert f"{dnp.ZOO_MIN_ROWS_FOR_MULTIPROC:,}" in message, "and above which size"


def test_the_advice_matches_what_the_resolver_actually_returns(dnp, monkeypatch):
    """Drive both branches of the claim above, rather than only reading it."""

    class _Split:
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

    class _Trainer:
        def __init__(self, split):
            self.train_dataset = split
            self.eval_dataset = None

    monkeypatch.setattr(dnp, "multiprocessing_start_method", lambda: "fork")
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 1000)
    monkeypatch.setattr(dnp.sys, "platform", "linux")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "0")

    over = dnp.resolve_responses_only_num_proc(
        _Trainer(_Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC + 1)), None
    )
    under = dnp.resolve_responses_only_num_proc(
        _Trainer(_Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC - 1)), None
    )
    assert over == 1, "over the threshold the best expressible request is one worker"
    assert under is None, "under it the Zoo's own guard already goes in-process"


def test_probe_rejects_a_start_method_the_host_does_not_offer(monkeypatch, dnp):
    """Reject start methods not offered; Windows' default said fork (issues 3211 and 3397)."""
    import sys as _sys
    import types

    fake = types.ModuleType("multiprocess")
    fake.get_start_method = lambda allow_none = False: None
    fake.get_all_start_methods = lambda: ["spawn"]
    context = types.ModuleType("multiprocess.context")
    context._default_context = types.SimpleNamespace(
        _default_context = types.SimpleNamespace(_name = "fork"),
    )
    fake.context = context
    monkeypatch.setitem(_sys.modules, "multiprocess", fake)

    assert dnp.multiprocessing_start_method() == "spawn"

    monkeypatch.setattr(dnp.sys, "platform", "win32")
    assert dnp.get_dataset_num_proc(8) is None
    assert dnp.get_dataset_num_proc(8, serial_as_none = False) is None


# ---------- the module's own shape ----------


def test_the_module_imports_nothing_but_the_standard_library():
    """Stdlib-only at import; psutil and multiprocess are optional, so their absence degrades."""
    tree = ast.parse(MODULE_PATH.read_text(encoding = "utf-8"))
    top_level = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level += [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top_level.append((node.module or "").split(".")[0])

    assert set(top_level) <= {"__future__", "contextlib", "os", "sys", "typing"}, (
        f"dataset_num_proc grew a non-stdlib top-level import: {sorted(set(top_level))}"
    )


def test_it_is_reachable_as_unsloth_zoo_dataset_num_proc():
    """unsloth/models/rl.py bakes this import into generated trainers; use a subprocess with
    UNSLOTH_ZOO_DISABLE_GPU_INIT=1 (__init__ needs unsloth); skipping would retire the canary."""
    import os
    import subprocess

    result = _import_the_dotted_path(UNSLOTH_ZOO_DISABLE_GPU_INIT = "1")
    if result.returncode != 0 and "Pytorch is not installed" in result.stderr:
        pytest.skip("torch is not installed; the package __init__ cannot load")
    assert result.returncode == 0, result.stderr[-2000:]
    # The package prints a banner on import, so read the last line, not all of it.
    assert result.stdout.strip().splitlines()[-1] == "unsloth_zoo.dataset_num_proc", (
        result.stdout
    )


def _import_the_dotted_path(**environment):
    """``from unsloth_zoo.dataset_num_proc import ...`` in a fresh interpreter."""
    import os
    import subprocess

    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from unsloth_zoo.dataset_num_proc import get_dataset_num_proc\n"
            "print(get_dataset_num_proc.__module__)",
        ],
        capture_output = True,
        text = True,
        cwd = str(REPO_ROOT),
        env = dict(os.environ, **environment),
    )


def test_the_generated_import_works_without_the_escape_hatch():
    """Imports as a generated trainer file does, without UNSLOTH_ZOO_DISABLE_GPU_INIT: UNSLOTH_IS_PRESENT=1 is set
    rather than skipped on; only a missing unsloth package skips (find_spec)."""
    if importlib.util.find_spec("unsloth") is None:
        pytest.skip("unsloth is not installed; the package __init__ cannot load")
    result = _import_the_dotted_path(UNSLOTH_IS_PRESENT = "1")
    if result.returncode != 0 and "Pytorch is not installed" in result.stderr:
        pytest.skip("the package __init__ cannot load here: no torch")
    assert result.returncode == 0, result.stderr[-2000:]
    # The package prints a banner on import, so read the last line, not all of it.
    assert result.stdout.strip().splitlines()[-1] == "unsloth_zoo.dataset_num_proc", (
        result.stdout
    )



class _Split:
    """Minimal sized stand-in for a datasets.Dataset."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


# ---------- containers: the host is not what this process may use ----------


def test_memory_budget_follows_the_cgroup_not_the_host(monkeypatch, dnp):
    """psutil reports host RAM inside a container, so a 2GB pod on a 512GB box must size from the cgroup, not the host, to avoid OOM kills."""
    psutil = pytest.importorskip("psutil")
    _force_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 64)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: type("m", (), {"available": 512 * 1024**3})()
    )
    monkeypatch.setattr(dnp, "_cgroup_free_bytes", lambda: None)
    assert dnp.get_dataset_num_proc(None) == dnp.AUTO_NUM_PROC_CAP

    monkeypatch.setattr(dnp, "_cgroup_free_bytes", lambda: 2 * 1024**3)
    assert dnp.get_dataset_num_proc(None) is None, "a 2GB container has no room for workers"

    monkeypatch.setattr(dnp, "_cgroup_free_bytes", lambda: 8 * 1024**3)
    assert dnp.get_dataset_num_proc(None) == 4


def test_memory_already_spent_in_the_container_is_not_counted_as_free(monkeypatch, dnp):
    # Otherwise a container that has spent most of its limit still reads as free.
    psutil = pytest.importorskip("psutil")
    _force_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 64)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: type("m", (), {"available": 512 * 1024**3})()
    )
    monkeypatch.setattr(dnp, "_cgroup_free_bytes", lambda: 32 * 1024**3)
    assert dnp.get_dataset_num_proc(None) == dnp.AUTO_NUM_PROC_CAP

    # 30 of the 32GB already spent leaves 2, which is not enough for workers.
    monkeypatch.setattr(dnp, "_cgroup_free_bytes", lambda: 2 * 1024**3)
    assert dnp.get_dataset_num_proc(None) is None


def test_cpu_count_follows_the_affinity_mask(monkeypatch, dnp):
    # Under taskset or Slurm pinning, the host count is not what this process can run on.
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "cpu_count", lambda *a, **k: 128)
    monkeypatch.setattr(dnp, "_cgroup_cpu_quota", lambda: None)
    monkeypatch.setattr(dnp.os, "sched_getaffinity", lambda pid: set(range(4)), raising = False)
    assert dnp._usable_cpus() == 4


def test_cpu_count_follows_a_fractional_cgroup_quota(monkeypatch, dnp):
    # Kubernetes cpu 500m is cpu.max '50000 100000' (0.5 cores); requiring a whole core would fall back to the host count, sizing workers from every host core.
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "cpu_count", lambda *a, **k: 128)
    monkeypatch.setattr(dnp.os, "sched_getaffinity", lambda pid: set(range(128)), raising = False)
    monkeypatch.setattr(dnp, "_cgroup_cpu_quota", lambda: 0.5)
    assert dnp._usable_cpus() == 1


def test_a_single_usable_cpu_tokenizes_in_process(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 1)
    assert dnp.get_dataset_num_proc(None) is None


def test_the_cgroup_readers_never_raise(dnp):
    # They run on every auto-sizing call, on hosts with no cgroup at all.
    free = dnp._cgroup_free_bytes()
    assert free is None or (isinstance(free, int) and free >= 0)
    quota = dnp._cgroup_cpu_quota()
    assert quota is None or isinstance(quota, float)


# ---------- the zoo reads the other module ----------


def _force_stdlib_start_method(monkeypatch, dnp, method):
    real = dnp._module_start_method
    monkeypatch.setattr(
        dnp,
        "_module_start_method",
        lambda name: method if name == "multiprocessing" else real(name),
    )


def test_serial_is_one_when_the_two_modules_disagree(monkeypatch, dnp, capsys):
    """Stdlib fork vs multiprocess spawn picks cpu_count + 4 workers (issues 3211 and 3397)."""
    _force_start_method(monkeypatch, dnp, "spawn")
    _force_stdlib_start_method(monkeypatch, dnp, "fork")

    trainer = type("t", (), {"train_dataset": _Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC * 2)})()
    assert dnp.resolve_responses_only_num_proc(trainer, None) == 1
    assert dnp.resolve_responses_only_num_proc(trainer, 16) == 1
    assert "disagree about the start method" in capsys.readouterr().out


def test_serial_stays_none_when_the_zoo_would_refuse_workers_too(monkeypatch, dnp):
    # macOS: multiprocess forks, stdlib spawns. Its own veto fires, so None is genuinely in-process.
    _force_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setattr(dnp.sys, "platform", "darwin")
    _force_stdlib_start_method(monkeypatch, dnp, "spawn")

    trainer = type("t", (), {"train_dataset": _Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC * 2)})()
    assert dnp.resolve_responses_only_num_proc(trainer, None) is None
    assert dnp.resolve_responses_only_num_proc(trainer, 16) is None


def test_agreeing_modules_are_left_alone(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    _force_stdlib_start_method(monkeypatch, dnp, "fork")
    _force_cpus(monkeypatch, dnp, 32)
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: type("m", (), {"available": 256 * 1024**3})()
    )
    monkeypatch.setattr(dnp, "_cgroup_free_bytes", lambda: None)

    trainer = type("t", (), {"train_dataset": _Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC * 2)})()
    assert dnp.resolve_responses_only_num_proc(trainer, None) == dnp.AUTO_NUM_PROC_CAP
    assert dnp.resolve_responses_only_num_proc(trainer, 1) == 1


def _fake_cgroup_module(monkeypatch, v2_dirs = (), v1_dirs = ()):
    import types

    def _read_first_line(path):
        return path.read_text() if path.is_file() else None

    def _parse_limit(raw):
        if not raw or raw.strip() == "max":
            return None
        try:
            return int(raw.strip())
        except ValueError:
            return None

    fake = types.ModuleType("unsloth_zoo.hf_xet_tuning")
    fake._cgroup_v2_dirs = lambda: list(v2_dirs)
    fake._cgroup_v1_dirs = lambda controller: list(v1_dirs)
    fake._read_first_line = _read_first_line
    fake._parse_limit = _parse_limit
    fake.cgroup_memory_limit = lambda: None
    fake.cgroup_cpu_limit = lambda: None
    monkeypatch.setitem(sys.modules, "unsloth_zoo.hf_xet_tuning", fake)
    return fake


def test_free_memory_pairs_each_limit_with_its_own_usage(monkeypatch, dnp, tmp_path):
    """The binding limit and the usage that fills it are often an ancestor's: a leaf's usage against a slice limit
    counts siblings' spend as free, and root memory.current against a unit's MemoryMax leaves every run with nothing."""
    slice_dir = tmp_path / "user.slice"
    leaf = slice_dir / "session.scope"
    leaf.mkdir(parents = True)

    # The slice caps 32GB with 30 spent, mostly by a sibling; the leaf caps 16GB with 1 spent.
    (slice_dir / "memory.max").write_text("34359738368\n")
    (slice_dir / "memory.current").write_text("32212254720\n")
    (leaf / "memory.max").write_text("17179869184\n")
    (leaf / "memory.current").write_text("1073741824\n")

    _fake_cgroup_module(monkeypatch, v2_dirs = [leaf, slice_dir])
    # 34 - 32 = 2GB from the slice, 16 - 1 = 15GB from the leaf. The slice binds.
    assert dnp._cgroup_free_bytes() == 2 * 1024**3


def test_free_memory_is_never_negative(monkeypatch, dnp, tmp_path):
    # An over-committed cgroup reports more usage than its limit under pressure.
    leaf = tmp_path / "scope"
    leaf.mkdir()
    (leaf / "memory.max").write_text("1073741824\n")
    (leaf / "memory.current").write_text("2147483648\n")
    _fake_cgroup_module(monkeypatch, v2_dirs = [leaf])
    assert dnp._cgroup_free_bytes() == 0


def test_an_unlimited_cgroup_is_not_a_ceiling(monkeypatch, dnp, tmp_path):
    leaf = tmp_path / "scope"
    leaf.mkdir()
    (leaf / "memory.max").write_text("max\n")
    (leaf / "memory.current").write_text("1073741824\n")
    _fake_cgroup_module(monkeypatch, v2_dirs = [leaf])
    assert dnp._cgroup_free_bytes() is None


def test_a_readable_limit_with_no_readable_usage_still_binds(monkeypatch, dnp, tmp_path):
    leaf = tmp_path / "scope"
    leaf.mkdir()
    (leaf / "memory.max").write_text("2147483648\n")
    _fake_cgroup_module(monkeypatch, v2_dirs = [leaf])
    assert dnp._cgroup_free_bytes() == 2 * 1024**3


def _old_zoo(monkeypatch, memory_limit = None):
    """An unsloth_zoo predating the private cgroup helpers, with only the public reader."""
    import types

    fake = types.ModuleType("unsloth_zoo.hf_xet_tuning")
    fake.cgroup_memory_limit = lambda: memory_limit
    fake.cgroup_cpu_limit = lambda: None
    monkeypatch.setitem(sys.modules, "unsloth_zoo.hf_xet_tuning", fake)
    return fake


def test_the_unaided_reader_subtracts_usage_too(monkeypatch, dnp, tmp_path):
    """Limit alone counts usage as free: subtract it or map() children OOM-killed (issue 2693)."""
    _old_zoo(monkeypatch, memory_limit = 8 * 1024**3)
    leaf = tmp_path / "kubepods" / "podabc"
    leaf.mkdir(parents = True)
    (leaf / "memory.max").write_text("8589934592\n")
    (leaf / "memory.current").write_text("6442450944\n")

    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(dnp, "_proc_self_cgroup", lambda: ["0::/kubepods/podabc"])
    assert dnp._cgroup_free_bytes() == 2 * 1024**3


def test_the_unaided_reader_walks_to_the_binding_ancestor(monkeypatch, dnp, tmp_path):
    """Same pairing rule as the helper-backed path: the slice's limit binds, with the slice's usage."""
    _old_zoo(monkeypatch)
    slice_dir = tmp_path / "user.slice"
    leaf = slice_dir / "session.scope"
    leaf.mkdir(parents = True)
    (slice_dir / "memory.max").write_text("34359738368\n")
    (slice_dir / "memory.current").write_text("32212254720\n")
    (leaf / "memory.max").write_text("17179869184\n")
    (leaf / "memory.current").write_text("1073741824\n")

    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(dnp, "_proc_self_cgroup", lambda: ["0::/user.slice/session.scope"])
    assert dnp._cgroup_free_bytes() == 2 * 1024**3


def test_the_unaided_reader_handles_cgroup_v1(monkeypatch, dnp, tmp_path):
    _old_zoo(monkeypatch)
    leaf = tmp_path / "memory" / "slurm" / "job_1"
    leaf.mkdir(parents = True)
    (leaf / "memory.limit_in_bytes").write_text("4294967296\n")
    (leaf / "memory.usage_in_bytes").write_text("3221225472\n")

    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(
        dnp, "_proc_self_cgroup", lambda: ["7:memory,blkio:/slurm/job_1"],
    )
    assert dnp._cgroup_free_bytes() == 1024**3


def test_the_unaided_reader_ignores_the_unlimited_sentinels(monkeypatch, dnp, tmp_path):
    _old_zoo(monkeypatch)
    v2 = tmp_path / "scope"
    v2.mkdir()
    (v2 / "memory.max").write_text("max\n")
    (v2 / "memory.current").write_text("1073741824\n")
    v1 = tmp_path / "memory"
    v1.mkdir()
    # v1's "unlimited": a near-2^63 sentinel, not a 8-exabyte ceiling.
    (v1 / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    (v1 / "memory.usage_in_bytes").write_text("1073741824\n")

    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(dnp, "_proc_self_cgroup", lambda: ["0::/scope", "7:memory:/"])
    assert dnp._cgroup_free_bytes() is None


def test_the_unaided_reader_is_never_negative(monkeypatch, dnp, tmp_path):
    _old_zoo(monkeypatch)
    leaf = tmp_path / "scope"
    leaf.mkdir()
    (leaf / "memory.max").write_text("1073741824\n")
    (leaf / "memory.current").write_text("2147483648\n")
    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(dnp, "_proc_self_cgroup", lambda: ["0::/scope"])
    assert dnp._cgroup_free_bytes() == 0


def test_the_unaided_reader_keeps_the_public_limit_as_a_last_resort(monkeypatch, dnp, tmp_path):
    """With no readable cgroup tree, an older Zoo's public limit is still a ceiling and tighter than psutil's host-wide view inside a container."""
    _old_zoo(monkeypatch, memory_limit = 4 * 1024**3)
    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(dnp, "_proc_self_cgroup", lambda: [])
    assert dnp._cgroup_free_bytes() == 4 * 1024**3


def test_the_unaided_reader_never_raises(monkeypatch, dnp):
    """It runs on every auto-sizing call under an older zoo, on hosts with no cgroup at all."""
    _old_zoo(monkeypatch)
    free = dnp._cgroup_free_bytes_unaided()
    assert free is None or (isinstance(free, int) and free >= 0)


def _no_hf_xet_tuning(monkeypatch):
    """Neither the private helpers nor the public readers: no unsloth_zoo at all."""
    import builtins

    real_import = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name == "unsloth_zoo.hf_xet_tuning":
            raise ImportError("older unsloth_zoo")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)


def test_no_unsloth_zoo_and_no_cgroup_is_not_a_ceiling(monkeypatch, dnp, tmp_path):
    # Cgroup tree is pointed away from the host: the unaided reader needs no unsloth_zoo, so the real /sys/fs/cgroup would fail on CI and pass on a laptop.
    _no_hf_xet_tuning(monkeypatch)
    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(dnp, "_proc_self_cgroup", lambda: [])
    assert dnp._cgroup_free_bytes() is None
    assert dnp._cgroup_cpu_quota() is None


def test_no_unsloth_zoo_still_reads_the_cgroup(monkeypatch, dnp, tmp_path):
    """The point of the unaided reader: the ceiling survives having no zoo to ask."""
    _no_hf_xet_tuning(monkeypatch)
    leaf = tmp_path / "scope"
    leaf.mkdir()
    (leaf / "memory.max").write_text("8589934592\n")
    (leaf / "memory.current").write_text("6442450944\n")
    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(dnp, "_proc_self_cgroup", lambda: ["0::/scope"])
    assert dnp._cgroup_free_bytes() == 2 * 1024**3
    # The CPU quota reader has no unaided path, so it stays silent.
    assert dnp._cgroup_cpu_quota() is None


def test_env_forced_serial_is_in_process_on_a_small_split(monkeypatch, dnp):
    """UNSLOTH_DATASET_NUM_PROC=0 must give None, not 1: 1 bypasses the small-split guard."""
    _force_start_method(monkeypatch, dnp, "fork")
    _force_stdlib_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "0")

    small = type("t", (), {"train_dataset": _Split(100)})()
    assert dnp.resolve_responses_only_num_proc(small, 1) is None
    assert dnp.resolve_responses_only_num_proc(small, None) is None

    # Over the threshold the guard is gone, and 1 is the least it can be given.
    big = type("t", (), {"train_dataset": _Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC * 2)})()
    assert dnp.resolve_responses_only_num_proc(big, 1) == 1


def test_a_memory_starved_explicit_count_is_in_process_on_a_small_split(monkeypatch, dnp):
    # Same without the env var: the memory clamp resolves to serial, exactly encodable here.
    _force_start_method(monkeypatch, dnp, "fork")
    _force_stdlib_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 0)

    small = type("t", (), {"train_dataset": _Split(100)})()
    assert dnp.resolve_responses_only_num_proc(small, 16) is None


def test_an_explicit_count_the_host_can_afford_is_untouched_by_the_row_guard(monkeypatch, dnp):
    _force_start_method(monkeypatch, dnp, "fork")
    _force_stdlib_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setattr(dnp, "_affordable_workers", lambda: 1000)

    small = type("t", (), {"train_dataset": _Split(100)})()
    assert dnp.resolve_responses_only_num_proc(small, 4) == 4


def test_the_fixture_really_neutralises_the_zoo_readers(dnp):
    """Patch hf_xet_tuning in sys.modules: unsloth_zoo/__init__ may raise after importing it."""
    module = sys.modules.get("unsloth_zoo.hf_xet_tuning")
    if module is None:
        pytest.skip("unsloth_zoo.hf_xet_tuning is not reachable here")
    assert Path(module.CGROUP_ROOT).as_posix().startswith("/nonexistent"), module.CGROUP_ROOT
    assert module._cgroup_v2_dirs() == []
    assert module._cgroup_v1_dirs("memory") == []


def test_standardize_data_formats_routes_through_the_policy(monkeypatch):
    """standardize_data_formats must route through the dataset_num_proc policy: its own heuristic read stdlib
    multiprocessing and under memory pressure fell back to num_proc=1, a Pool(1) on datasets >= 4.1."""
    datasets = pytest.importorskip("datasets")
    dnp_module = pytest.importorskip("unsloth_zoo.dataset_num_proc")
    dataset_utils = pytest.importorskip("unsloth_zoo.dataset_utils")

    real = dnp_module.get_dataset_num_proc
    seen = {}

    def recording(desired = None, **kwargs):
        seen["desired"] = desired
        return real(desired, **kwargs)

    monkeypatch.setattr(dnp_module, "get_dataset_num_proc", recording)
    dataset = datasets.Dataset.from_dict({
        "conversations": [
            [{"from": "human", "value": f"q{i}"}, {"from": "gpt", "value": f"a{i}"}]
            for i in range(6)
        ]
    })
    captured = {}
    monkeypatch.setattr(
        datasets.Dataset, "map", lambda self, *a, **kw: (captured.update(kw), self)[1]
    )
    dataset_utils.standardize_data_formats(dataset, num_proc = 1)
    assert seen["desired"] == 1, "the policy was never consulted"
    assert captured["num_proc"] is None, "num_proc=1 is a Pool(1) on datasets >= 4.1"


def test_the_helper_backed_reader_pairs_v1_limits_with_their_own_usage(
    monkeypatch, dnp, tmp_path
):
    """v1 limits pair with their own usage; a leaf's usage vs a slice limit over-subscribes."""
    slice_dir = tmp_path / "slurm"
    leaf = slice_dir / "job_1"
    leaf.mkdir(parents = True)
    (slice_dir / "memory.limit_in_bytes").write_text("34359738368\n")
    (slice_dir / "memory.usage_in_bytes").write_text("32212254720\n")
    (leaf / "memory.limit_in_bytes").write_text("17179869184\n")
    (leaf / "memory.usage_in_bytes").write_text("1073741824\n")

    _fake_cgroup_module(monkeypatch, v1_dirs = [leaf, slice_dir])
    # 34 - 32 = 2GB from the slice, 16 - 1 = 15GB from the leaf. The slice binds.
    assert dnp._cgroup_free_bytes() == 2 * 1024**3


def test_the_unaided_reader_picks_the_right_line_under_systemd_hybrid(
    monkeypatch, dnp, tmp_path
):
    """The v2 line '0::' in /proc/self/cgroup is not first (a v1 line precedes it), so reading line 0 would miss it."""
    _no_hf_xet_tuning(monkeypatch)
    v2_leaf = tmp_path / "user.slice" / "app.scope"
    v2_leaf.mkdir(parents = True)
    (v2_leaf / "memory.max").write_text("8589934592\n")
    (v2_leaf / "memory.current").write_text("6442450944\n")
    # The v1 controller root names a different path, so reading the first line misses the limit.
    v1_leaf = tmp_path / "memory" / "slurm" / "job_1"
    v1_leaf.mkdir(parents = True)
    (v1_leaf / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    (v1_leaf / "memory.usage_in_bytes").write_text("0\n")

    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(
        dnp,
        "_proc_self_cgroup",
        lambda: ["12:memory:/slurm/job_1", "0::/user.slice/app.scope"],
    )
    assert dnp._cgroup_free_bytes() == 2 * 1024**3


def test_a_bool_num_proc_counts_as_auto_for_the_responses_only_resolver(monkeypatch, dnp):
    """train_on_responses_only reads `type(num_proc) is not int` as auto, so a bool True must resolve as auto too, not as an explicit count on a small split."""
    monkeypatch.setattr(dnp, "multiprocessing_start_method", lambda: "fork")
    _force_cpus(monkeypatch, dnp, 64)

    class _Trainer:
        def __init__(self, split):
            self.train_dataset = split
            self.eval_dataset = None

    small = _Trainer(_Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC - 1))
    # Passed straight back, so the helper still sees "auto" and runs the small split in-process.
    assert dnp.resolve_responses_only_num_proc(small, True) is True


def test_a_dict_eval_dataset_is_measured_by_its_splits_not_its_keys(monkeypatch, dnp):
    """len() of a dict of splits counts keys, not rows; two large splits would divert the resolver to the small-split branch and serialise the job."""
    monkeypatch.setattr(dnp, "multiprocessing_start_method", lambda: "fork")
    _force_cpus(monkeypatch, dnp, 64)

    class _Trainer:
        def __init__(self, train, evaluation):
            self.train_dataset = train
            self.eval_dataset = evaluation

    big = _Split(dnp.ZOO_MIN_ROWS_FOR_MULTIPROC * 2)
    trainer = _Trainer(_Split(8), {"a": big, "b": big})
    assert dnp.resolve_responses_only_num_proc(trainer, None) == dnp.AUTO_NUM_PROC_CAP


def test_environment_override_reports_what_the_hatch_says(monkeypatch, dnp):
    """The public reader behind the environment override hatch, which callers use to explain the override before acting on it."""
    monkeypatch.delenv(dnp.NUM_PROC_ENV_VAR, raising = False)
    assert dnp.environment_override() == (False, None)

    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "12")
    assert dnp.environment_override() == (True, 12)

    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "0")
    assert dnp.environment_override() == (True, None)

    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "banana")
    assert dnp.environment_override() == (False, None)


def test_standardize_data_formats_passes_no_num_proc_for_an_iterable_dataset():
    """IterableDataset.map() has no num_proc parameter, so the policy call must stay in the sized-dataset branch or streaming datasets raise TypeError."""
    datasets = pytest.importorskip("datasets")
    dataset_utils = pytest.importorskip("unsloth_zoo.dataset_utils")

    dataset = datasets.Dataset.from_dict({
        "conversations": [
            [{"from": "human", "value": f"q{i}"}, {"from": "gpt", "value": f"a{i}"}]
            for i in range(6)
        ]
    })
    captured = {}
    streaming = dataset.to_iterable_dataset()
    original = type(streaming).map

    def _capture(self, *args, **kwargs):
        captured.update(kwargs)
        return self

    try:
        type(streaming).map = _capture
        dataset_utils.standardize_data_formats(streaming)
    finally:
        type(streaming).map = original
    assert captured, "map() was never called, so this asserts nothing"
    assert "num_proc" not in captured, "IterableDataset.map() has no such parameter"


def test_the_unaided_reader_picks_its_own_v1_line_too(monkeypatch, dnp, tmp_path):
    """A v1 memory line that is not first (a pids line precedes it, as in a Slurm step); reading line 0 walks a missing directory and loses the ceiling."""
    _no_hf_xet_tuning(monkeypatch)
    v2_leaf = tmp_path / "user.slice" / "app.scope"
    v2_leaf.mkdir(parents = True)
    (v2_leaf / "memory.max").write_text("8589934592\n")
    (v2_leaf / "memory.current").write_text("6442450944\n")
    # 4GB capped, 3 spent: 1GB free, which is less than the v2 side's 2GB.
    v1_leaf = tmp_path / "memory" / "slurm" / "job_1"
    v1_leaf.mkdir(parents = True)
    (v1_leaf / "memory.limit_in_bytes").write_text("4294967296\n")
    (v1_leaf / "memory.usage_in_bytes").write_text("3221225472\n")

    monkeypatch.setattr(dnp, "CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(
        dnp,
        "_proc_self_cgroup",
        lambda: [
            "11:pids:/user.slice/user-1000.slice/session-3.scope",
            "10:memory:/slurm/job_1",
            "0::/user.slice/app.scope",
        ],
    )
    assert dnp._cgroup_free_bytes() == 1024**3


def test_the_hatch_wins_on_a_small_split_too(monkeypatch, dnp):
    """On a split under the threshold the resolver would stand down, which would discard a hand-set count; the env hatch must still win there."""
    _force_start_method(monkeypatch, dnp, "fork")
    _force_stdlib_start_method(monkeypatch, dnp, "fork")
    monkeypatch.setenv(dnp.NUM_PROC_ENV_VAR, "16")

    small = type("t", (), {"train_dataset": _Split(100)})()
    assert dnp.resolve_responses_only_num_proc(small, None) == 16

