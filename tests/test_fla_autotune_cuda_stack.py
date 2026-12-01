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

"""The vendored fla autotuner gives back the CUDA per-thread stack a spilling candidate grew (fla PR #1868).

The driver sizes the stack of every resident thread for the largest frame it has launched and keeps it, so one
spilling autotune candidate held that memory for the rest of the process. Each case runs in a fresh process (a
fresh CUDA context) with its own Triton cache, so the candidates are compiled and benchmarked."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest
from packaging import version

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
if version.parse(triton.__version__.split("+")[0]) < version.parse("3.3"):
    pytest.skip("vendored fla needs triton>=3.3", allow_module_level = True)
needs_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)),
    reason = "the stack limit belongs to a CUDA context",
)

_CACHE_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo/_vendored/fla/ops/utils/cache.py"

_CHILD = textwrap.dedent(
    """
    import ctypes, importlib.util, json, sys
    import torch, triton, triton.language as tl

    spec = importlib.util.spec_from_file_location("fla_cache_under_test", sys.argv[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    @triton.jit
    def row_shift(X, Y, N, BLOCK: tl.constexpr):
        # BLOCK >= N keeps the whole row live across the reduction (1 warp, 32768 floats: spills);
        # the small block streams the row twice and never spills.
        if BLOCK >= N:
            offs = tl.arange(0, BLOCK)
            x = tl.load(X + offs, mask = offs < N, other = -float("inf"))
            tl.store(Y + offs, x - tl.max(x, 0), mask = offs < N)
        else:
            m = tl.full([BLOCK], -float("inf"), tl.float32)
            for start in range(0, N, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                m = tl.maximum(m, tl.load(X + offs, mask = offs < N, other = -float("inf")))
            row_max = tl.max(m, 0)
            for start in range(0, N, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                tl.store(Y + offs, tl.load(X + offs, mask = offs < N) - row_max, mask = offs < N)

    configs = [triton.Config({"BLOCK": 32768}, num_warps = 1), triton.Config({"BLOCK": 1024}, num_warps = 4)]
    if sys.argv[2] == "plain":  # a plain triton.autotune kernel given autotune_cache_kwargs' do_bench
        tuned = triton.autotune(configs = configs, key = ["N"], do_bench = mod.restore_cuda_stack_bench)(row_shift)
    else:
        tuned = mod.fla_cache_autotune(configs = configs, key = ["N"])(row_shift)

    lib = ctypes.CDLL("libcuda.so.1")
    def limit():
        size = ctypes.c_size_t()
        assert lib.cuCtxGetLimit(ctypes.byref(size), 0) == 0
        return size.value

    N = 32768
    x = torch.randn(N, device = "cuda")
    y = torch.empty_like(x)
    before = limit()
    tuned[(1,)](x, y, N)
    torch.cuda.synchronize()
    after = limit()
    compiled = row_shift.warmup(x, y, N, BLOCK = 32768, num_warps = 1, grid = (1,))
    compiled._init_handles()
    spills = compiled.n_spills
    best = tuned.best_config.kwargs["BLOCK"]
    assert torch.equal(y, x - x.max())
    print("RESULT " + json.dumps(dict(before = before, after = after, restores = getattr(mod, "_STACK_RESTORES", 0),
                                      spills = spills, best = best)))
    """
)


def _run(tmp_path, autotuner = "fla", **env):
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    cache_dir = tmp_path / "triton_cache"
    out = subprocess.run(
        [sys.executable, str(script), str(_CACHE_PATH), autotuner],
        capture_output = True,
        text = True,
        env = dict(os.environ, TRITON_CACHE_DIR = str(cache_dir), **env),
        timeout = 600,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :])


@needs_nvidia
@pytest.mark.parametrize("autotuner", ["fla", "plain"])
def test_spilling_candidate_gives_the_stack_back(tmp_path, autotuner):
    result = _run(tmp_path, autotuner, UNSLOTH_FLA_RESTORE_CUDA_STACK = "1")
    assert result["spills"] > 0, result  # the candidate really spills
    if result["best"] != 1024:
        pytest.skip(f"the spilling config won the benchmark here, so its launch needs the stack: {result}")
    assert result["restores"] >= 1, result
    assert result["after"] == result["before"], result


@needs_nvidia
def test_kill_switch_keeps_the_grown_stack(tmp_path):
    result = _run(tmp_path, UNSLOTH_FLA_RESTORE_CUDA_STACK = "0")
    assert result["spills"] > 0, result
    assert result["restores"] == 0, result
    assert result["after"] > result["before"], result


def test_plain_autotune_kernels_get_the_restoring_bench():
    """Plain triton.autotune kernels get the restoring do_bench; fla_cache_autotune ones restore in _bench."""
    code = textwrap.dedent(
        """
        import pathlib, sys, types
        vendored = pathlib.Path(sys.argv[1]).resolve()
        # Stub the parents so fla's `unsloth_zoo._vendored.fla` import skips unsloth_zoo/__init__.
        for name, path in (("unsloth_zoo", vendored.parent), ("unsloth_zoo._vendored", vendored)):
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__path__ = [str(path)]
        sys.path.insert(0, str(vendored))
        import inspect, triton
        from fla.modules.l2norm import l2norm_fwd_kernel, l2norm_fwd_kernel1
        from fla.utils import autotune_cache_kwargs
        def bench_of(k):  # Triton < 3.4 stores do_bench, later ones _do_bench
            return k.__dict__.get("_do_bench", k.__dict__.get("do_bench"))
        if "do_bench" in inspect.signature(triton.runtime.autotuner.autotune).parameters:
            assert bench_of(l2norm_fwd_kernel1) is autotune_cache_kwargs["do_bench"]
        assert type(l2norm_fwd_kernel).__name__ == "CachedAutotuner"
        assert not getattr(bench_of(l2norm_fwd_kernel), "_unsloth_restores_cuda_stack", False)
        assert sys.modules["unsloth_zoo._vendored.fla"].__file__.startswith(str(vendored))
        print("OK")
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(_CACHE_PATH.parents[3])], capture_output = True, text = True, timeout = 300,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stdout + out.stderr
