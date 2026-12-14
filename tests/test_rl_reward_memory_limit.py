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

"""A reward or strategy that allocates far more memory than allowed must fail inside its child process
(MemoryError) under memory_limit_mb / UNSLOTH_RL_REWARD_MAX_MEMORY_MB, while the trainer process survives
and a normal reward is unaffected."""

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

BIG = 4 << 30      # 4 GiB, far above the cap
SMALL = 64 << 20   # 64 MiB, well inside it
MID = 1 << 30      # 1 GiB, above the 512 MiB cap: proves no cap without committing 4 GiB uncapped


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
    assert _rss_bytes() - rss_before < (256 << 20)  # the parent did not grow
    assert capped(SMALL) == 64.0  # a normal reward still runs under the cap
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
    # No cap configured: a request above the cap is served, as before.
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
    # Generated code that can swallow any exception runs in the long-lived helper process.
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
        assert play(strategy, SMALL) == SMALL  # same helper, still alive
        assert R._catch_all_helper[0] is helper and helper.poll() is None
        # A different limit respawns the helper with it.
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
