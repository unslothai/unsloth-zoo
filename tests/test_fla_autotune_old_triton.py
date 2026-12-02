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

import importlib.util
import json
import pathlib
import types
from unittest.mock import patch

import pytest

pytest.importorskip("torch")
triton = pytest.importorskip("triton")

_CACHE_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo/_vendored/fla/ops/utils/cache.py"


class _Triton30Autotuner:
    def __init__(self, fn, arg_names, configs, key, reset_to_zero, restore_value, pre_hook=None,
                 post_hook=None, prune_configs_by=None, warmup=25, rep=100, use_cuda_graph=False):
        self.fn, self.configs, self.cache = fn, configs, {}
        # Triton 3.0 keeps the key as indices into arg_names and has no `keys` attribute.
        self.arg_names, self.key_idx = arg_names, [arg_names.index(k) for k in key]
        self.num_warmups, self.num_reps = warmup, rep
        self.pre_hook = pre_hook or (lambda args, reset_only=False: 0)
        self.post_hook = post_hook or (lambda args, exception: 0)

    def run(self, *args, **kwargs):
        return "launched"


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
    tuner = mod.fla_cache_autotune(configs=configs, key=["x"], warmup=5, rep=7)(_fn())
    assert (tuner.num_warmups, tuner.num_reps) == (5, 7)


def test_newer_triton_kwargs_unchanged():
    mod = _load(_Triton38Autotuner)
    bench = lambda fn, quantiles: 0.0  # noqa: E731
    configs = [triton.Config({}, num_warps=w) for w in (1, 2)]
    tuner = mod.fla_cache_autotune(configs=configs, key=["x"], reset_to_zero=["y"], do_bench=bench)(_fn())
    assert (tuner.num_warmups, tuner.num_reps, tuner.do_bench) == (None, None, bench)
    assert tuner.pre_hook.__name__ == "_pre_hook"
    # Marked restoring benches are dropped: CachedAutotuner._bench already restores the CUDA stack.
    restoring = lambda fn, quantiles: 0.0  # noqa: E731
    restoring._unsloth_restores_cuda_stack = True
    tuner = mod.fla_cache_autotune(configs=configs, key=["x"], do_bench=restoring)(_fn())
    assert tuner.do_bench is None


def test_installed_triton_signature():
    mod = _load(triton.runtime.autotuner.Autotuner)
    assert mod._AUTOTUNER_INIT_PARAMS.keys() >= {"warmup", "rep", "use_cuda_graph"}


def _cached_kernel_fn(tmp_path, monkeypatch, mod, launches):
    # One exact FLA_CACHE_MODE=strict entry for key N=4 that picks BLOCK=32.
    def kernel(x, N, BLOCK):
        pass
    entry = {"autotune_key": [4], "config": {"kwargs": {"BLOCK": 32}, "num_warps": 4, "num_stages": 2, "num_ctas": 1}}
    (tmp_path / "kernel.json").write_text(json.dumps(
        {"kernel_name": "kernel", "autotune_entries": {mod.AutotuneKey.key_hash((4,)): entry}}))
    monkeypatch.setenv("FLA_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(mod, "FLA_CACHE_MODE", mod.FlaCacheMode.STRICT)
    configs = [triton.Config({"BLOCK": b}, num_warps=4) for b in (16, 32)]
    fn = types.SimpleNamespace(arg_names=["x", "N", "BLOCK"], fn=kernel, __name__="kernel",
                               run=lambda *a, **kw: launches.append(kw) or "launched")
    return mod.fla_cache_autotune(configs=configs, key=["N"])(fn)


def test_strict_cache_lookup_on_triton_30_autotuner(tmp_path, monkeypatch):
    # Triton 3.0 has no Autotuner.keys: the first launch used to raise AttributeError before any lookup.
    mod = _load(_Triton30Autotuner)
    mod.TRITON_ABOVE_3_4_0 = False
    tuner = _cached_kernel_fn(tmp_path, monkeypatch, mod, [])
    assert tuner.run(1, N=4) == "launched"
    assert tuner.cache[(4,)].kwargs == {"BLOCK": 32}


def test_strict_cache_hit_skips_tuning_on_installed_triton(tmp_path, monkeypatch):
    mod = _load(triton.runtime.autotuner.Autotuner)
    launches = []
    try:
        tuner = _cached_kernel_fn(tmp_path, monkeypatch, mod, launches)
    except RuntimeError as e:  # Triton 3.3 needs an active GPU driver to build an Autotuner
        pytest.skip(f"no triton driver: {e}")
    tuner._bench = lambda *a, **kw: pytest.fail("benchmarked despite a strict cache hit")
    assert tuner.run(1, N=4) == "launched"
    assert launches[-1]["BLOCK"] == 32
