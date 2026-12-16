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

import collections
import random
import sys
import time

import numpy as np
import pytest

import pickle

from unsloth_zoo.rl_environments import (
    _result_loads,
    _run_in_subprocess,
    create_locked_down_function,
    execute_with_time_limit,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "fork start method")


def _play(strategy):
    return strategy(None)


def _play_with_grid(strategy):
    return dict(strategy(None), grid = np.arange(4))


_REDUCE_SLEEP = '''def strategy(board):
    import time
    def reduce(self):
        return (time.sleep, (3,))
    Reply = type("Reply", (), {"__reduce__": reduce})
    return Reply()
'''

_REDUCE_SEED = '''def strategy(board):
    import random
    def reduce(self):
        return (random.seed, (1234,))
    Reply = type("Reply", (), {"__reduce__": reduce})
    return Reply()
'''


def test_reduce_from_generated_code_does_not_run_in_parent():
    strategy = create_locked_down_function(_REDUCE_SLEEP)
    start = time.monotonic()
    with pytest.raises(Exception, match = "may only return plain data"):
        _run_in_subprocess(_play, 10, (strategy,), {}, start_method = "fork")
    assert time.monotonic() - start < 2.5, "time.sleep named by the strategy ran in the parent"


def test_reduce_from_generated_callee_does_not_run_in_parent():
    strategy = create_locked_down_function(_REDUCE_SLEEP)
    start = time.monotonic()
    with pytest.raises(Exception, match = "may only return plain data"):
        _run_in_subprocess(strategy, 10, (None,), {}, start_method = "fork")
    assert time.monotonic() - start < 2.5, "time.sleep named by the strategy ran in the parent"


def test_execute_with_time_limit_on_generated_strategy():
    strategy = create_locked_down_function(_REDUCE_SLEEP)
    start = time.monotonic()
    with pytest.raises(Exception, match = "may only return plain data"):
        execute_with_time_limit(10)(strategy)(None)
    assert time.monotonic() - start < 2.5, "time.sleep named by the strategy ran in the parent"


def test_reduce_cannot_reseed_parent_rng():
    strategy = create_locked_down_function(_REDUCE_SEED)
    random.seed(99)
    expected = random.Random(99).random()
    with pytest.raises(Exception, match = "may only return plain data"):
        _run_in_subprocess(_play, 10, (strategy,), {}, start_method = "fork")
    assert random.random() == expected


def test_plain_results_still_returned():
    strategy = create_locked_down_function('''def strategy(board):
    import collections
    return {"move": "W", "steps": 3, "seen": collections.Counter("aab"), "pair": (1.5, None)}
''')
    out = _run_in_subprocess(_play_with_grid, 10, (strategy,), {}, start_method = "fork")
    assert out["move"] == "W" and out["steps"] == 3 and out["pair"] == (1.5, None)
    assert np.array_equal(out["grid"], np.arange(4))
    assert out["seen"] == collections.Counter("aab")


@pytest.mark.parametrize("protocol", [4, 5])
def test_numpy_arrays_load_under_each_default_protocol(protocol):
    arr = np.arange(12, dtype = np.float32).reshape(3, 4)
    out = _result_loads(pickle.dumps(("ok", {"a": arr, "t": arr.T, "s": np.float64(2.5)}), protocol = protocol))
    assert np.array_equal(out[1]["a"], arr) and np.array_equal(out[1]["t"], arr.T) and out[1]["s"] == 2.5


class _Custom:
    def __init__(self, value):
        self.value = value


def _make_custom():
    return _Custom(7)


def test_trusted_function_without_generated_code_keeps_full_results():
    out = _run_in_subprocess(_make_custom, 10, (), {}, start_method = "fork")
    assert isinstance(out, _Custom) and out.value == 7


def test_timeout_still_kills_runaway_strategy():
    strategy = create_locked_down_function('''def strategy(board):
    while True:
        pass
''')
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        _run_in_subprocess(_play, 1, (strategy,), {}, start_method = "fork")
    assert time.monotonic() - start < 5
