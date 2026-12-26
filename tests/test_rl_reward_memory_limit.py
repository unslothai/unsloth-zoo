# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest

import unsloth_zoo.rl_environments as R
from unsloth_zoo.rl_environments import (
    RemoteTracebackError,
    create_locked_down_function,
    execute_with_time_limit,
)

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "RLIMIT_DATA cap is Linux only")

BIG = 4 << 30
SMALL = 64 << 20
MID = 1 << 30      # 1 GiB: above the 512 MiB cap, yet safe to commit when uncapped.


def _reward(n):
    buf = bytearray(n)
    buf[-1] = 1  # touch it
    return float(len(buf) >> 20)


def _rss_bytes():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_process_backend_caps_memory(start_method):
    capped = execute_with_time_limit(60, backend = "process", start_method = start_method, memory_limit_mb = 512)(_reward)
    rss_before = _rss_bytes()
    with pytest.raises(RemoteTracebackError, match = "MemoryError"):
        capped(BIG)
    assert _rss_bytes() - rss_before < (256 << 20)
    assert capped(SMALL) == 64.0
    assert R._resolve_memory_limit(None) is None or os.environ.get(R._MEMORY_LIMIT_ENV)


def test_env_var_caps_memory(monkeypatch):
    monkeypatch.setenv("UNSLOTH_RL_REWARD_MAX_MEMORY_MB", "512")
    capped = execute_with_time_limit(60, backend = "process", start_method = "fork")(_reward)
    with pytest.raises(RemoteTracebackError, match = "MemoryError"):
        capped(BIG)
    assert capped(SMALL) == 64.0


def test_default_is_unbounded(monkeypatch):
    monkeypatch.delenv("UNSLOTH_RL_REWARD_MAX_MEMORY_MB", raising = False)
    assert R._resolve_memory_limit(None) is None
    assert R._resolve_memory_limit(0) is None
    uncapped = execute_with_time_limit(60, backend = "process", start_method = "fork")(lambda n: len(bytearray(n)))
    assert uncapped(MID) == MID


def test_bad_env_value_is_rejected(monkeypatch):
    monkeypatch.setenv("UNSLOTH_RL_REWARD_MAX_MEMORY_MB", "lots")
    with pytest.raises(ValueError, match = "UNSLOTH_RL_REWARD_MAX_MEMORY_MB"):
        R._resolve_memory_limit(None)


def test_non_linux_is_a_no_op(monkeypatch):
    monkeypatch.setattr(R.sys, "platform", "darwin")
    assert R._apply_memory_limit(512 << 20) is False


def _play(strategy, n):
    return strategy(n)


def test_catch_all_helper_caps_memory(monkeypatch):
    # Code that can swallow any exception runs in the long-lived helper process.
    strategy = create_locked_down_function(
        "def strategy(n):\n"
        "    try:\n"
        "        return len(bytearray(n))\n"
        "    except ValueError:\n"
        "        return -1\n"
        "    finally:\n"
        "        pass\n"
    )
    assert R._runs_in_helper(strategy)
    R._stop_catch_all_helper()
    try:
        play = execute_with_time_limit(60, memory_limit_mb = 512)(_play)
        with pytest.raises(MemoryError):
            play(strategy, BIG)
        helper = R._catch_all_helper[0]
        assert R._catch_all_helper[4] == 512 << 20
        assert play(strategy, SMALL) == SMALL
        assert R._catch_all_helper[0] is helper and helper.poll() is None
        assert execute_with_time_limit(60)(_play)(strategy, MID) == MID
        assert R._catch_all_helper[4] is None and R._catch_all_helper[0] is not helper
    finally:
        R._stop_catch_all_helper()


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_non_finite_limit_is_rejected(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_RL_REWARD_MAX_MEMORY_MB", value)
    with pytest.raises(ValueError, match = "finite"):
        R._resolve_memory_limit(None)


def test_non_linux_limit_warns(monkeypatch):
    monkeypatch.setattr(R.sys, "platform", "darwin")
    monkeypatch.setattr(R, "_memory_limit_warned", False)
    with pytest.warns(UserWarning, match = "Linux only"):
        R._resolve_memory_limit(512)


def _play_after_helper_died(strategy, n):
    R._stop_catch_all_helper()  # what a broken reply pipe does mid-call
    return strategy(n)


def test_helper_restart_keeps_requested_limit(monkeypatch):
    monkeypatch.delenv("UNSLOTH_RL_REWARD_MAX_MEMORY_MB", raising = False)
    strategy = create_locked_down_function(
        "def strategy(n):\n"
        "    try:\n"
        "        return len(bytearray(n))\n"
        "    except ValueError:\n"
        "        return -1\n"
        "    finally:\n"
        "        pass\n"
    )
    R._stop_catch_all_helper()
    try:
        play = execute_with_time_limit(60, memory_limit_mb = 512)(_play_after_helper_died)
        with pytest.raises(MemoryError):
            play(strategy, BIG)
        assert R._catch_all_helper[4] == 512 << 20
    finally:
        R._stop_catch_all_helper()
