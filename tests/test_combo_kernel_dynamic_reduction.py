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

"""A combo-kernel group holding a persistent reduction over a dynamic size makes torch 2.10 / 2.11 Inductor raise
"Dynamic shape on reduction dimension is not supported" while it generates the benchmark kernel (seen in a
DeepSeek-V4.1 pipeline parallel stage backward on 2x T4). Unsloth skips that group instead of failing the compile."""

import pytest


def _wrapped(raise_with):
    from unsloth_zoo.temporary_patches.common import _wrap_speedup_by_combo_kernel
    calls = []

    def original(self, nodes):
        calls.append(nodes)
        if raise_with is not None:
            raise raise_with
        return True
    return _wrap_speedup_by_combo_kernel(original), calls


def test_dynamic_reduction_group_is_skipped():
    import torch._inductor.config as config
    wrapped, calls = _wrapped(RuntimeError("Dynamic shape on reduction dimension is not supported"))
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        assert wrapped(object(), ["a", "b"]) is False
    assert calls == [["a", "b"]]


def test_other_errors_still_raise():
    import torch._inductor.config as config
    wrapped, _ = _wrapped(RuntimeError("some other Inductor failure"))
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        with pytest.raises(RuntimeError, match = "some other Inductor failure"):
            wrapped(object(), ["a"])
    wrapped, _ = _wrapped(ValueError("Dynamic shape on reduction dimension is not supported"))
    with pytest.raises(ValueError):
        wrapped(object(), ["a"])


def test_benchmark_result_passes_through():
    import torch._inductor.config as config
    wrapped, calls = _wrapped(None)
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        assert wrapped(object(), ["a"]) is True
    with config.patch({"deterministic": True, "benchmark_combo_kernel": True}):
        assert wrapped(object(), ["a"]) is False  # determinism still skips before benchmarking
    assert len(calls) == 1


def test_scheduler_is_patched_on_import():
    from unsloth_zoo.temporary_patches.common import combo_kernels_supported
    from torch._inductor.scheduler import Scheduler
    if not combo_kernels_supported():
        pytest.skip(reason = "combo kernels are off on this torch (combo_kernels_supported() is False)")
    assert getattr(Scheduler.speedup_by_combo_kernel, "_unsloth_dynamic_reduction_skip", False)
