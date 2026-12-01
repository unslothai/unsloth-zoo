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

"""A selected aiter backend that cannot run reports its SDPA fallback once per failure kind (#18924)."""

import logging
import types

import pytest
import torch

from unsloth_zoo import device_type
from unsloth_zoo.temporary_patches import amd_aiter


def _tensor():
    t = types.SimpleNamespace(
        is_cuda = True, device = torch.device("cuda", 0), dtype = torch.bfloat16, requires_grad = False,
        shape = (1, 4, 8, 64),
    )
    t.transpose = lambda *a: t
    return t


@pytest.fixture
def selected(monkeypatch, request):
    import transformers.integrations.sdpa_attention as sdpa
    monkeypatch.setattr(device_type, "is_hip", lambda: True)
    monkeypatch.setattr(device_type, "AMD_PER_DEVICE_CACHES", False)
    monkeypatch.setattr(sdpa, "sdpa_attention_forward", lambda *a, **k: "sdpa")
    monkeypatch.setattr(amd_aiter, "_REPORTED", set(), raising = False)
    seen = []

    class _Seen(logging.Handler):
        def emit(self, record):
            if "aiter" in record.getMessage():
                seen.append(record.getMessage())
    handler = _Seen(level = logging.WARNING)
    log = logging.getLogger("unsloth_zoo.log")
    log.addHandler(handler)
    request.addfinalizer(lambda: log.removeHandler(handler))

    def use(fn):
        monkeypatch.setattr(device_type, "get_amd_flash_attn_func", lambda *a: fn)
        module = types.SimpleNamespace(is_causal = True, num_key_value_groups = 1)
        return [amd_aiter.aiter_attention_forward(module, _tensor(), _tensor(), _tensor(), None) for _ in range(3)]
    return use, seen


def test_a_raising_kernel_reports_once(selected):
    use, seen = selected

    def broken(*a, **k):
        raise RuntimeError("no kernel for head_dim 64 on gfx1151")
    assert use(broken) == ["sdpa"] * 3
    assert len(seen) == 1 and "RuntimeError" in seen[0] and "gfx1151" in seen[0] and "SDPA" in seen[0], seen


def test_each_failure_kind_reports_once(selected):
    use, seen = selected
    use(lambda *a, **k: None)
    use(None)
    use(lambda *a, **k: None)
    assert len(seen) == 2, seen
    assert "returned no output" in seen[0] and "not available on cuda:0" in seen[1], seen


def test_routine_gates_and_the_kill_switch_stay_silent(selected, monkeypatch):
    use, seen = selected
    calls = []

    def broken(*a, **k):
        calls.append(1)
        raise RuntimeError("never reached")
    monkeypatch.setenv("UNSLOTH_DISABLE_AITER", "1")
    use(broken)
    monkeypatch.delenv("UNSLOTH_DISABLE_AITER")
    module = types.SimpleNamespace(is_causal = True, num_key_value_groups = 1)
    q = _tensor()
    q.requires_grad = True  # training: inference-only fast path, by design
    assert amd_aiter.aiter_attention_forward(module, q, _tensor(), _tensor(), None) == "sdpa"
    assert seen == [] and calls == []


def test_a_working_kernel_says_nothing(selected):
    use, seen = selected
    out = torch.zeros(1, 8, 4, 64)
    got = use(lambda *a, **k: out)
    assert all(g[0].shape == out.shape for g in got) and seen == []


def test_reporting_inside_fullgraph_compile_falls_back(selected):
    _, seen = selected

    def kernel(q):
        raise RuntimeError("no kernel")

    def forward(q):
        amd_aiter._report_fallback("unavailable", q.device)
        try:
            return kernel(q)
        except Exception as e:
            amd_aiter._report_fallback("raised", e)
        amd_aiter._report_fallback("none")
        return q + 1

    q = torch.ones(2)
    assert torch.equal(torch.compile(forward, fullgraph = True, backend = "eager")(q), q + 1)
    assert seen == []
    forward(q)
    assert len(seen) == 3, seen
