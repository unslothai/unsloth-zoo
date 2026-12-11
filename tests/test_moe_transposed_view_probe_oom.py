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

"""An out-of-memory error inside the transposed-view grouped_mm probe is no verdict: it must not latch the
contiguous copy, else every later grouped_mm call copies the whole expert stack."""
import pytest
import torch

import unsloth_zoo.temporary_patches.moe_utils as M

_OOM = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError


def _reference_grouped_mm(x, w, offs):
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    return torch.cat([x[s:e] @ w[g] for g, (s, e) in enumerate(zip(starts, ends))])


class _FlakyGroupedMM:
    """torch._grouped_mm stand-in: raises `exc` for the first `fail` calls, then computes; records operand layouts."""

    def __init__(self, fail, exc):
        self.fail, self.exc, self.calls, self.weight_contiguous = fail, exc, 0, []

    def __call__(self, x, w, offs = None):
        self.calls += 1
        if self.calls <= self.fail:
            raise self.exc
        self.weight_contiguous.append(w.is_contiguous())
        return _reference_grouped_mm(x, w, offs)


@pytest.fixture
def cpu_probe(monkeypatch):
    monkeypatch.setattr(M, "_TORCH_GROUPED_MM_AVAILABLE", True)
    monkeypatch.setattr(M, "_TRANSPOSED_VIEW_GROUPED_MM_SAFE", None)
    monkeypatch.setattr(M, "_TRANSPOSED_VIEW_SAFE_BY_KIND", {})
    # Earlier GPU tests in the session anchor a real home card; start from an unprobed, mixed-host state.
    monkeypatch.setattr(M, "_TORCH_GROUPED_MM_SUPPORTED", None)
    monkeypatch.setattr(M, "_GROUPED_MM_HOME", None, raising = False)
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", False, raising = False)
    monkeypatch.setattr(M, "_grouped_mm_survives_out_of_process", lambda device: True)
    monkeypatch.setattr(M, "_grouped_mm_home", lambda: torch.device("cpu"))
    monkeypatch.setattr(M, "_grouped_mm_probe_device", lambda: torch.device("cpu"))

    def install(fail, exc = None):
        fake = _FlakyGroupedMM(fail, exc if exc is not None else _OOM("CUDA out of memory. Tried to allocate 2.00 MiB"))
        monkeypatch.setattr(torch, "_grouped_mm", fake, raising = False)   # absent on torch 2.4
        return fake
    return install


def test_probe_returns_none_on_out_of_memory(cpu_probe):
    cpu_probe(fail = 1)
    assert M._transposed_view_probe(torch.device("cpu")) is None
    # A RuntimeError carrying the allocator message is the same transient condition.
    cpu_probe(fail = 1, exc = RuntimeError("CUDA error: out of memory"))
    assert M._transposed_view_probe(torch.device("cpu")) is None


def test_probe_still_declines_on_other_errors(cpu_probe):
    cpu_probe(fail = 1, exc = RuntimeError("grouped_mm: unsupported layout"))
    assert M._transposed_view_probe(torch.device("cpu")) is False


def test_home_flag_not_latched_after_out_of_memory(cpu_probe):
    cpu_probe(fail = 1)
    assert M._probe_transposed_view_grouped_mm_is_safe() is False
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None, "an OOM must not latch the contiguous copy"
    assert M._probe_transposed_view_grouped_mm_is_safe() is True
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is True


def test_home_flag_latched_on_real_decline(cpu_probe):
    cpu_probe(fail = 1, exc = RuntimeError("grouped_mm: unsupported layout"))
    assert M._probe_transposed_view_grouped_mm_is_safe() is False
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is False


def test_foreign_kind_not_latched_after_out_of_memory(cpu_probe, monkeypatch):
    monkeypatch.setattr(M, "_grouped_mm_foreign_kind", lambda device: ("other-gpu", 7, 5, None))
    cpu_probe(fail = 1)
    assert M._probe_transposed_view_grouped_mm_is_safe(torch.device("cpu")) is False
    assert ("other-gpu", 7, 5, None) not in M._TRANSPOSED_VIEW_SAFE_BY_KIND
    assert M._probe_transposed_view_grouped_mm_is_safe(torch.device("cpu")) is True
    assert M._TRANSPOSED_VIEW_SAFE_BY_KIND[("other-gpu", 7, 5, None)] is True


def test_supported_probe_does_not_latch_view_on_out_of_memory(cpu_probe, monkeypatch):
    kind = ("other-gpu", 7, 5, None)
    monkeypatch.setattr(M, "_grouped_mm_foreign_kind", lambda device: kind)
    monkeypatch.setattr(M, "_TORCH_GROUPED_MM_SUPPORTED_BY_KIND", {})
    monkeypatch.setattr(M, "_grouped_mm_runs_on", lambda device: True)
    cpu_probe(fail = 1)
    assert M._probe_torch_grouped_mm_supported(torch.device("cpu")) is True
    assert kind not in M._TRANSPOSED_VIEW_SAFE_BY_KIND
    assert M._transposed_view_safe_on(torch.device("cpu")) is True


def test_grouped_mm_native_keeps_the_view_after_one_out_of_memory(cpu_probe, monkeypatch):
    """The product effect: after one OOM in the probe, later calls feed the transposed view, not a copy."""
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", True)
    monkeypatch.setattr(M, "_native_backward_pad", lambda inputs, weight: 0)
    monkeypatch.setattr(M, "_count_grouped_mm_sync", lambda *args, **kwargs: None)
    fake = cpu_probe(fail = 1)
    gen = torch.Generator().manual_seed(0)
    E, N, K, T = 4, 16, 8, 12
    x = torch.randn(T, K, generator = gen)
    weight = torch.randn(E, N, K, generator = gen).transpose(-2, -1)   # stored [E, N, K], used as [E, K, N]
    offs = torch.tensor([3, 6, 9, 12], dtype = torch.int32)
    want = _reference_grouped_mm(x, weight.contiguous(), offs)
    for _ in range(3):
        fake.weight_contiguous.clear()
        torch.testing.assert_close(M._grouped_mm_native(x, weight, offs), want)
        last = fake.weight_contiguous[-1]
    # First call: probe OOMed, safe copy for that call only. Later calls: probe passed, view kept.
    assert last is False, "grouped_mm still receives a contiguous copy of the expert stack after a transient OOM"
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is True
