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

import os
import subprocess
import sys
import textwrap
import types

import pytest
import torch


def _minor():
    major, minor = torch.__version__.split(".")[:2]
    return int(major), int(minor)


def _node():
    return types.SimpleNamespace(get_device = lambda: torch.device("cpu"), is_reduction = lambda: False)


def test_combo_kernel_grouping_skipped_only_under_determinism():
    from unsloth_zoo.temporary_patches.common import combo_kernels_supported
    import torch._inductor.config as config
    from torch._inductor.scheduler import Scheduler
    if not combo_kernels_supported():
        pytest.skip(reason = "combo kernels are off on this torch (combo_kernels_supported() is False)")
    assert getattr(Scheduler.speedup_by_combo_kernel, "_unsloth_deterministic_skip", False)
    nodes = [_node(), _node()]
    with config.patch({"deterministic": True, "benchmark_combo_kernel": True}):
        assert Scheduler.speedup_by_combo_kernel(object(), nodes) is False
    with config.patch({"deterministic": False, "benchmark_combo_kernel": False}):
        assert Scheduler.speedup_by_combo_kernel(object(), nodes) is True
    with config.patch({"deterministic": True, "benchmark_combo_kernel": False}):
        assert Scheduler.speedup_by_combo_kernel(object(), nodes) is True


def test_compile_options_unchanged():
    from unsloth_zoo.temporary_patches.common import get_torch_compile_options
    options = get_torch_compile_options(combo_kernels = True)
    assert options.get("combo_kernels") is True
    assert options.get("benchmark_combo_kernel") is (torch.version.hip is None)


def test_combo_benchmark_off_only_on_rocm(monkeypatch):
    from unsloth_zoo.temporary_patches.common import get_torch_compile_options
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising = False)
    assert get_torch_compile_options(combo_kernels = True).get("benchmark_combo_kernel") is False
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    assert get_torch_compile_options(combo_kernels = True).get("benchmark_combo_kernel") is True


_ROPE = textwrap.dedent('''
    import torch
    import unsloth_zoo
    from unsloth_zoo.temporary_patches.common import get_torch_compile_options

    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim = -1)

    def apply_rotary_pos_emb(q, k, cos, sin):
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

    torch.use_deterministic_algorithms(True, warn_only = True)
    options = get_torch_compile_options(combo_kernels = True)
    compiled = torch.compile(apply_rotary_pos_emb, options = options, fullgraph = True)
    q = torch.randn(2, 8, 13, 64, device = "cuda", dtype = torch.float32)
    k = torch.randn(2, 2, 13, 64, device = "cuda", dtype = torch.float32)
    cos = torch.randn(2, 13, 64, device = "cuda", dtype = torch.float32)
    sin = torch.randn(2, 13, 64, device = "cuda", dtype = torch.float32)
    out = compiled(q, k, cos, sin)
    ref = apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(out, ref)
    print("COMPILED_OK")
''')


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "Inductor only benchmarks combo kernels on GPU")
def test_rope_compiles_under_deterministic_algorithms(tmp_path):
    if _minor() < (2, 10):
        pytest.skip(reason = "Unsloth enables combo kernels only from torch 2.10 (combo_kernels_supported)")
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"),
               TRITON_CACHE_DIR = str(tmp_path / "triton"))
    result = subprocess.run([sys.executable, "-c", _ROPE], env = env, capture_output = True, text = True,
                            timeout = 900)
    assert "COMPILED_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-4000:]
