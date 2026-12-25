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

"""A training run keeps no more freed Metal buffers than its steps use."""

import types

import pytest

mx = pytest.importorskip("mlx.core")
trainer_module = pytest.importorskip("unsloth_zoo.mlx.trainer")

GB = 10**9


@pytest.fixture
def machine(monkeypatch):
    state = types.SimpleNamespace(cache=int(5.5 * GB), active=GB, peak=3 * GB)

    def set_cache_limit(limit):
        before, state.cache = state.cache, limit
        return before

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "device_info", lambda *_: {"memory_size": 8 * GB, "max_recommended_working_set_size": int(5.7 * GB)})
    for name in ("set_memory_limit", "set_wired_limit"):
        monkeypatch.setattr(mx, name, lambda limit: 0)
    monkeypatch.setattr(mx, "set_cache_limit", set_cache_limit)
    monkeypatch.setattr(mx, "get_active_memory", lambda: state.active)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: state.peak)
    return state


def _trainer(**args):
    trainer = object.__new__(trainer_module.MLXTrainer)
    trainer.args = types.SimpleNamespace(**args)
    trainer._cache_limit = 0
    trainer._configure_memory_limits()
    return trainer


def test_the_cache_follows_the_step_and_is_restored(machine):
    trainer = _trainer()
    assert machine.cache == int(5.5 * GB)  # nothing is known before the first step
    trainer._limit_buffer_cache()
    assert machine.cache == 2 * GB  # what the step added
    machine.peak = 4 * GB
    trainer._limit_buffer_cache()
    assert machine.cache == 3 * GB
    machine.active = 2 * GB
    trainer._limit_buffer_cache()
    assert machine.cache == 3 * GB  # never lower again: a longer batch may come back
    trainer._restore_memory_limits()
    assert machine.cache == int(5.5 * GB)


def test_small_steps_keep_a_fifth_of_the_ram(machine):
    machine.peak = machine.active + 1000
    _trainer()._limit_buffer_cache()
    assert machine.cache == int(1.6 * GB)


@pytest.mark.parametrize("args, kept", [
    ({"cache_limit_gb": 2}, 2 * GB), ({"cache_limit_gb": 0}, int(5.5 * GB)), ({"disable_memory_limits": True}, int(5.5 * GB)),
])
def test_an_explicit_choice_wins(machine, args, kept):
    trainer = _trainer(**args)
    trainer._limit_buffer_cache()
    assert machine.cache == kept


def test_a_lower_limit_set_before_the_run_stays(machine):
    machine.cache = 100
    trainer = _trainer()
    trainer._limit_buffer_cache()
    assert machine.cache == 100
    trainer._restore_memory_limits()
    assert machine.cache == 100


def test_a_second_run_can_turn_the_limits_off(machine):
    trainer = _trainer()
    trainer._limit_buffer_cache()
    trainer._restore_memory_limits()
    trainer.args.disable_memory_limits, trainer._cache_limit = True, 0
    trainer._configure_memory_limits()
    trainer._limit_buffer_cache()
    assert machine.cache == int(5.5 * GB)
