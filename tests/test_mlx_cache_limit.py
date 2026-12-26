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
nn = pytest.importorskip("mlx.nn")
trainer_module = pytest.importorskip("unsloth_zoo.mlx.trainer")
from mlx_simulation import mlx_is_simulated  # noqa: E402

real_mlx = pytest.mark.skipif(mlx_is_simulated(), reason = "Requires native MLX")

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


MEMORY = int(7.6 * GB)  # what the process had before the run


@pytest.fixture
def memory(machine, monkeypatch):
    """The memory limits a run sets, in order."""
    limits = [MEMORY]

    def set_memory_limit(limit):
        limits.append(limit)
        return limits[-2]

    monkeypatch.setattr(mx, "set_memory_limit", set_memory_limit)
    return limits


def test_a_run_above_the_default_limit_gets_the_earlier_one(memory):
    trainer = _trainer()
    default = memory[-1]
    trainer._lift_memory_limit(default - 1)
    assert memory == [MEMORY, default]  # a run that fits keeps it
    trainer._lift_memory_limit(default + 10)
    trainer._lift_memory_limit(default + 10)
    assert memory == [MEMORY, default, MEMORY]
    trainer._restore_memory_limits()
    assert memory[-1] == MEMORY


def test_a_limit_someone_chose_stays(memory):
    trainer = _trainer(memory_limit_gb = 2)
    trainer._lift_memory_limit(100 * GB, pytest.fail)
    assert memory == [MEMORY, 2 * GB]
    memory[:] = [3 * GB]  # set before the run, below the default
    trainer = _trainer()
    trainer._lift_memory_limit(5 * GB)
    assert memory[-1] == memory[1]


@real_mlx
def test_a_run_that_does_not_fit_names_the_adapters_of_the_experts(memory):
    class LoRASwitchLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_a = mx.zeros((40, 1000, 5000))

    trainer, said = _trainer(), []
    trainer.model = nn.Module()
    trainer._lift_memory_limit(5 * GB, said.append)
    assert not said  # above the default limit, within what macOS recommends
    trainer._lift_memory_limit(6 * GB)
    trainer._lift_memory_limit(6 * GB, said.append)
    trainer._lift_memory_limit(7 * GB, said.append)
    assert len(said) == 1 and "6.0 GB" in said[0] and "max_seq_length" in said[0]
    trainer.model.up_proj, trainer.model.down_proj = LoRASwitchLinear(), LoRASwitchLinear()
    trainer._configure_memory_limits()
    trainer._lift_memory_limit(20 * GB, said.append)
    assert "6.4 GB" in said[1] and "down_proj, up_proj" in said[1]  # 16 bytes for each of the 400 million values


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed, self.proj = nn.Embedding(64, 8), nn.Linear(8, 64, bias = False)
        self._config = {"model_type": "tiny"}

    def __call__(self, input_ids):
        return self.proj(self.embed(input_ids))


@real_mlx
@pytest.mark.parametrize("peak, limits", [(2 * GB, 0), (5 * GB, 1)])
def test_a_real_run_above_the_limit_is_not_held_back(machine, memory, monkeypatch, tmp_path, capsys, peak, limits):
    from unsloth_zoo.mlx import _keep_layers

    monkeypatch.setattr(type(_keep_layers._PEAK), "since_mark", lambda self: peak)
    ids = mx.array([list(range(1, 11))])
    trainer = trainer_module.MLXTrainer(_TinyLM(), types.SimpleNamespace(pad_token_id = 0, eos_token_id = 2), [{"text": "a"}], args = trainer_module.MLXTrainingConfig(
        max_steps = 2, logging_steps = 1, save_steps = 0, use_cce = False, gradient_checkpointing = False,
        cast_norm_output_to_input_dtype = False, output_dir = str(tmp_path)))
    trainer._prepare_data = lambda _is_vlm: ([(ids, mx.array([[0, 9]]), None)] * 2, None)
    trainer.save_model = lambda *_args, **_kwargs: None
    trainer.train()
    assert len(memory) == 3 + limits  # the default, what the step found, the end of the run
    assert memory[-1] == MEMORY and memory[1] < MEMORY
