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

"""fla_cache_autotune builds on Triton 3.0 (the torch 2.4 / 2.5 floor): its Autotuner takes no do_bench,
defaults warmup / rep to 25 / 100 and has no user_defined_pre_hook / user_defined_post_hook."""

import importlib.util
import pathlib
import types
from unittest.mock import patch

import pytest

pytest.importorskip("torch")
triton = pytest.importorskip("triton")

_CACHE_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo/_vendored/fla/ops/utils/cache.py"


class _Triton30Autotuner:
    """Triton 3.0.0 Autotuner.__init__ signature and the attributes the subclass reads."""

    def __init__(self, fn, arg_names, configs, key, reset_to_zero, restore_value, pre_hook=None,
                 post_hook=None, prune_configs_by=None, warmup=25, rep=100, use_cuda_graph=False):
        self.fn, self.configs, self.cache = fn, configs, {}
        self.num_warmups, self.num_reps = warmup, rep
        self.pre_hook = pre_hook or (lambda args, reset_only=False: 0)
        self.post_hook = post_hook or (lambda args, exception: 0)


class _Triton38Autotuner(_Triton30Autotuner):
    def __init__(self, fn, arg_names, configs, key, reset_to_zero, restore_value, pre_hook=None,
                 post_hook=None, prune_configs_by=None, warmup=None, rep=None, use_cuda_graph=False,
                 do_bench=None, cache_results=False):
        super().__init__(fn, arg_names, configs, key, reset_to_zero, restore_value)
        self.num_warmups, self.num_reps, self.do_bench = warmup, rep, do_bench
        self.reset_to_zero, self.restore_value = reset_to_zero or [], restore_value or []
        self.user_defined_pre_hook, self.user_defined_post_hook = pre_hook is not None, post_hook is not None


def _load(autotuner):
    import triton.runtime.autotuner as A
    spec = importlib.util.spec_from_file_location("fla_cache_old_triton", _CACHE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with patch.object(A, "Autotuner", autotuner):
        spec.loader.exec_module(mod)
    return mod


def _fn():
    def kernel(x, y):
        pass
    return types.SimpleNamespace(arg_names=["x", "y"], fn=kernel, __name__="kernel")


def test_builds_on_triton_30_autotuner():
    mod = _load(_Triton30Autotuner)
    mod.TRITON_ABOVE_3_4_0 = False
    configs = [triton.Config({}, num_warps=w) for w in (1, 2)]
    tuner = mod.fla_cache_autotune(configs=configs, key=["x"], reset_to_zero=["y"], restore_value=["x"],
                                   do_bench=lambda fn, quantiles: 0.0)(_fn())
    assert (tuner.num_warmups, tuner.num_reps) == (25, 100)
    # An explicit warmup / rep still reaches Triton 3.0.
    tuner = mod.fla_cache_autotune(configs=configs, key=["x"], warmup=5, rep=7)(_fn())
    assert (tuner.num_warmups, tuner.num_reps) == (5, 7)


def test_newer_triton_kwargs_unchanged():
    mod = _load(_Triton38Autotuner)
    bench = lambda fn, quantiles: 0.0  # noqa: E731
    configs = [triton.Config({}, num_warps=w) for w in (1, 2)]
    tuner = mod.fla_cache_autotune(configs=configs, key=["x"], reset_to_zero=["y"], do_bench=bench)(_fn())
    assert (tuner.num_warmups, tuner.num_reps, tuner.do_bench) == (None, None, bench)
    # Still installs the None-safe reset hook on Triton with user_defined_pre_hook.
    assert tuner.pre_hook.__name__ == "_pre_hook"
    # The cuda-stack restoring bench stays dropped (CachedAutotuner._bench restores already).
    restoring = lambda fn, quantiles: 0.0  # noqa: E731
    restoring._unsloth_restores_cuda_stack = True
    tuner = mod.fla_cache_autotune(configs=configs, key=["x"], do_bench=restoring)(_fn())
    assert tuner.do_bench is None


def test_installed_triton_signature():
    mod = _load(triton.runtime.autotuner.Autotuner)
    assert mod._AUTOTUNER_INIT_PARAMS.keys() >= {"warmup", "rep", "use_cuda_graph"}
