# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A new size-1 packed shape forces a long recompile."""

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
    assert model._unsloth_seq_packing_grad_ok is True

    ns = h._run(model, h.LONG)
    assert ns["_pack_use"] is True
    assert model.packed_calls == calls + 1
