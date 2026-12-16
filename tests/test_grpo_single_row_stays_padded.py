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

"""A one-row GRPO batch (every advantage zero: the zero-advantage skip keeps row 0 alone) takes the padded loop,
before and after packing is trusted. Taking the packed path once trusted gave the compiled decoder layers a new
one-document (size-1) packed shape, a 20-40 s forward + backward recompile at the first all-zero step after the
first step with a nonzero advantage. The real grad block of grpo_accumulated_loss is exec'd on CPU."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

torch = pytest.importorskip("torch")

import test_grpo_packed_grad_oom_recovery as h


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GRPO_SEQ_PACKING", raising = False)
    monkeypatch.delenv("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", raising = False)


def _one_row():
    return h.LONG[1:].clone()


def test_single_row_is_padded_before_packing_is_trusted():
    model = h._Model()
    ns = h._run(model, _one_row())
    assert ns["_pack_use"] is False
    assert model.packed_calls == 0


def test_single_row_stays_padded_after_packing_is_trusted():
    model = h._Model()
    ns = h._run(model, h.LONG)
    assert ns["_pack_use"] is True and model._unsloth_seq_packing_grad_ok is True
    calls = model.packed_calls
    assert calls == 1

    ns = h._run(model, _one_row())
    assert ns["_pack_use"] is False, "one row must not take the packed path"
    assert model.packed_calls == calls
    # the padded loop still scores it: nothing was disabled for later multi-row batches
    assert model._unsloth_seq_packing_grad_ok is True

    ns = h._run(model, h.LONG)
    assert ns["_pack_use"] is True
    assert model.packed_calls == calls + 1
