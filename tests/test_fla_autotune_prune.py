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

"""CachedAutotuner drops fla autotune configs that never win (CPU only): each dropped config
needs its winning sibling in the same list, the measured picks survive, stage twins are merged
only on the archs where they compile to the same kernel, and UNSLOTH_FLA_AUTOTUNE_PRUNE=0 /
UNSLOTH_FLA_FULL_AUTOTUNE=1 keep every config."""

import importlib.util
import pathlib
import types

import pytest
from packaging import version

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
if version.parse(triton.__version__.split("+")[0]) < version.parse("3.3"):
    pytest.skip("vendored fla needs triton>=3.3", allow_module_level = True)

_CACHE_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo/_vendored/fla/ops/utils/cache.py"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FLA_AUTOTUNE_PRUNE", raising = False)
    monkeypatch.delenv("UNSLOTH_FLA_FULL_AUTOTUNE", raising = False)
    # The rules are CUDA ones and the module skips them on a ROCm build: run them as a CUDA build, so a ROCm
    # wheel (torch.version.hip set even on CPU) tests the same thing. test_rocm_keeps_every_config covers ROCm.
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    spec = importlib.util.spec_from_file_location("fla_cache_prune_under_test", _CACHE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _at(name):
    return types.SimpleNamespace(kernel_name = name, nargs = {})


def _names(configs):
    return [(tuple(sorted(c.kwargs.items())), c.num_warps, c.num_stages) for c in configs]


def _grid(kw_lists, warps, stages):
    out = [{}]
    for k, vals in kw_lists.items():
        out = [dict(d, **{k: v}) for d in out for v in vals]
    return [triton.Config(d, num_warps = w, num_stages = s) for d in out for w in warps for s in stages]


def test_dqkwg_drops_two_warps_only_on_128_tiles(m):
    configs = _grid({}, [2, 4, 8], [2, 3, 4])
    kept = m._drop_never_win(_at("chunk_bwd_kernel_dqkwg"), configs, {"BK": 128, "BV": 128}, capability = (8, 0))
    assert {c.num_warps for c in kept} == {4, 8} and len(kept) == 6
    kept = m._drop_never_win(_at("chunk_bwd_kernel_dqkwg"), configs, {"BK": 64, "BV": 64}, capability = (8, 9))
    assert kept == configs


def test_wy_dqkg_fused_sm80_list(m):
    # sm80 list: BK [32, 64] x BV [64, 128] x warps [2, 4, 8] x stages [2, 3, 4]; the A100 picks
    # were BK=32 BV=128 with 4 or 8 warps.
    configs = _grid({"BK": [32, 64], "BV": [64, 128]}, [2, 4, 8], [2, 3, 4])
    kept = m._drop_never_win(_at("chunk_kda_bwd_kernel_wy_dqkg_fused"), configs, {}, capability = (8, 0))
    assert sorted(_names(kept)) == sorted(
        ((("BK", 32), ("BV", bv)), w, 2) for bv in (64, 128) for w in (4, 8)
    )
    # sm100: stage twins compile differently there, so every stage is still timed.
    kept = m._drop_never_win(_at("chunk_kda_bwd_kernel_wy_dqkg_fused"), configs, {}, capability = (10, 0))
    assert len(kept) == 12 and {c.num_stages for c in kept} == {2, 3, 4}


def test_a_config_whose_sibling_is_not_offered_is_kept(m):
    # Hopper drops BK=32 with 4 warps from this list, so BK=64 with 4 warps has no sibling.
    configs = [c for c in _grid({"BK": [32, 64], "BV": [64, 128]}, [2, 4], [2])
               if not (c.kwargs["BK"] == 32 and c.num_warps == 4)]
    kept = m._drop_never_win(_at("chunk_kda_bwd_kernel_wy_dqkg_fused"), configs, {}, capability = (9, 0))
    assert sorted(_names(kept)) == sorted(
        [((("BK", 32), ("BV", bv)), 2, 2) for bv in (64, 128)] + [((("BK", 64), ("BV", bv)), 4, 2) for bv in (64, 128)]
    )
    # fwd_h on Blackwell offers only 2 warps: nothing to drop.
    configs = _grid({"BV": [32, 64]}, [2], [2, 3, 4])
    assert m._drop_never_win(_at("chunk_gated_delta_rule_fwd_kernel_h_blockdim64"), configs, {}) == configs


def test_intra_token_parallel_more_warps_than_heads(m):
    configs = _grid({"BH": [1, 2, 4, 8]}, [1, 2, 4, 8], [3])
    kept = m._drop_never_win(_at("chunk_kda_fwd_kernel_intra_token_parallel"), configs, {})
    assert all(c.num_warps <= c.kwargs["BH"] for c in kept) and len(kept) == 10


def test_rocm_keeps_every_config(m, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.2.0", raising = False)
    configs = _grid({}, [2, 4, 8], [2, 3, 4])
    assert m._drop_never_win(_at("chunk_bwd_kernel_dqkwg"), configs, {"BK": 128, "BV": 128}, capability = (8, 0)) == configs
    configs = _grid({"BH": [1, 2, 4, 8]}, [1, 2, 4, 8], [3])
    assert m._drop_never_win(_at("chunk_kda_fwd_kernel_intra_token_parallel"), configs, {}) == configs


def test_other_kernels_untouched(m):
    configs = _grid({}, [2, 4, 8], [2, 3, 4])
    for name in ("chunk_bwd_kernel_dv_local", "prepare_wy_repr_bwd_kernel", "recompute_w_u_fwd_kernel", None):
        assert m._drop_never_win(_at(name), configs, {"BK": 128, "BV": 128}, capability = (8, 0)) == configs


@pytest.mark.parametrize("env", [("UNSLOTH_FLA_AUTOTUNE_PRUNE", "0"), ("UNSLOTH_FLA_FULL_AUTOTUNE", "1")])
def test_kill_switches(m, monkeypatch, env):
    monkeypatch.setenv(*env)
    configs = _grid({"BK": [32, 64], "BV": [64, 128]}, [2, 4, 8], [2, 3, 4])
    assert m._drop_never_win(_at("chunk_kda_bwd_kernel_wy_dqkg_fused"), configs, {}, capability = (8, 0)) == configs


def test_prune_configs_runs_the_hook(m, monkeypatch):
    seen = []
    monkeypatch.setattr(m, "_drop_never_win", lambda at, configs, kwargs, repeats = None: seen.append(len(configs)) or configs[:1])
    monkeypatch.setattr(m.Autotuner, "prune_configs", lambda self, kwargs, *a, **k: self.configs)
    at = object.__new__(m.CachedAutotuner)
    at.configs, at.nargs, at.kernel_name = _grid({}, [2, 4], [2]), {}, "chunk_bwd_kernel_dqkwg"
    out = m.CachedAutotuner.prune_configs(at, {})
    assert seen == [2] and len(out) == 1 and at._unsloth_to_compile == out


def test_stage_twin_is_timed_once_per_twin(m, monkeypatch):
    # gla_fwd_o: 12 (BK, BV, warps) groups x 3 stages; each kept config stands for its 3 twins.
    configs = _grid({"BK": [32, 64], "BV": [64, 128]}, [2, 4, 8], [2, 3, 4])
    repeats = {}
    kept = m._drop_never_win(_at("chunk_gla_fwd_kernel_o"), configs, {}, capability = (8, 9), repeats = repeats)
    assert len(kept) == 12 and {c.num_stages for c in kept} == {2}
    assert {repeats[id(c)] for c in kept} == {3}
    # The benchmark keeps the best of the repeats, exactly as min over the twins did before.
    times = iter([[3.0, 3.0, 3.0], [1.0, 1.5, 2.0], [2.0, 2.0, 2.0]])
    monkeypatch.setattr(m.Autotuner, "_bench", lambda self, *a, config, **k: next(times))
    at = object.__new__(m.CachedAutotuner)
    at._unsloth_bench_repeats = {id(kept[0]): 3}
    assert m.CachedAutotuner._bench(at, config = kept[0]) == [1.0, 1.5, 2.0]


@pytest.mark.parametrize("capability", [(8, 6), (8, 9), (12, 0)])
def test_measured_card_compiles_one_config_per_kernel(m, capability):
    for name, (kwargs, warps, stages) in m._MEASURED_PICKS[capability].items():
        lists = {k: [16, 32, 64] for k in kwargs}
        configs = _grid(lists, [1, 2, 4, 8], [1, 2, 3, 4])
        pick = m._measured_pick(_at(name), configs, {"K": 128, "V": 128}, capability = capability)
        assert _names([pick]) == [(tuple(sorted(kwargs.items())), warps, stages)] and pick in configs


def test_every_measured_card_covers_every_kernel(m):
    names = [set(table) for table in m._MEASURED_PICKS.values()]
    assert len(names[0]) == 11 and all(n == names[0] for n in names)


@pytest.mark.parametrize("name", ["l2norm_fwd_kernel", "l2norm_bwd_kernel"])
def test_l2norm_pick_needs_the_measured_width(m, name):
    configs = _grid({"BT": [8, 16, 32]}, [1, 2, 4, 8], [3])
    for width in (64, 128, 256):
        pick = m._measured_pick(_at(name), configs, {"D": width, "BD": width}, capability = (12, 0))
        assert (pick is not None) == (width == 128)


@pytest.mark.parametrize("case", ["card", "shape", "not_offered", "kernel", "rocm", "prune_off", "full"])
def test_the_rest_still_tunes(m, monkeypatch, case):
    name, capability, call = "chunk_bwd_kernel_dqkwg", (8, 9), {"K": 128, "V": 128}
    configs = _grid({}, [4, 8], [2, 3, 4])
    if case == "card":
        capability = (8, 0)
    elif case == "shape":
        call = {"K": 64, "V": 128}
    elif case == "not_offered":
        configs = _grid({}, [8], [2, 3, 4])
    elif case == "kernel":
        name = "chunk_kda_bwd_kernel_intra"
    elif case == "rocm":
        monkeypatch.setattr(torch.version, "hip", "7.2.0", raising = False)
    elif case == "prune_off":
        monkeypatch.setenv("UNSLOTH_FLA_AUTOTUNE_PRUNE", "0")
    elif case == "full":
        monkeypatch.setenv("UNSLOTH_FLA_FULL_AUTOTUNE", "1")
    assert m._measured_pick(_at(name), configs, call, capability = capability) is None


def test_prune_configs_keeps_only_the_measured_pick(m, monkeypatch):
    monkeypatch.setattr(m.Autotuner, "prune_configs", lambda self, kwargs, *a, **k: self.configs)
    monkeypatch.setattr(m, "_operand_device", lambda autotuner, kwargs: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (12, 0))
    at = object.__new__(m.CachedAutotuner)
    at.configs, at.nargs, at.kernel_name = _grid({}, [2, 4, 8], [2, 3, 4]), {}, "chunk_bwd_kernel_dqkwg"
    out = m.CachedAutotuner.prune_configs(at, {"K": 128, "V": 128})
    assert _names(out) == [((), 4, 2)] and at._unsloth_to_compile == out
