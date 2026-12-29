# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest

pytest.importorskip("vllm")
import unsloth_zoo.vllm_utils as vu


@pytest.fixture
def adapters(tmp_path, monkeypatch):
    monkeypatch.setattr(vu, "_saved_adapter_merged_request", lambda *a, **k: None)
    monkeypatch.setattr(vu, "_check_lora_rank_fits", lambda *a, **k: None)
    monkeypatch.setattr(vu, "_saved_adapter_lora_keys", lambda *a, **k: [])
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 1, raising = False)
    vu._RESERVED_LORA_IDS.clear() if hasattr(vu, "_RESERVED_LORA_IDS") else None
    dirs = []
    for i in range(6):
        d = tmp_path / f"adapter_{i}"
        d.mkdir()
        dirs.append(str(d))
    return types.SimpleNamespace(vllm_engine = None), dirs


def test_automatic_ids_skip_explicit_ones(adapters):
    model, dirs = adapters
    ids = [
        vu.load_lora(model, dirs[0], lora_request_id = 2).lora_int_id,
        vu.load_lora(model, dirs[1]).lora_int_id,
        vu.load_lora(model, dirs[2]).lora_int_id,
        vu.load_lora(model, dirs[3], lora_request_id = 5).lora_int_id,
        vu.load_lora(model, dirs[4]).lora_int_id,
        vu.load_lora(model, dirs[5]).lora_int_id,
    ]
    # One adapter dir per id: a repeated id would serve another adapter's cached weights.
    assert len(set(ids)) == len(ids), ids
    assert ids[0] == 2 and ids[3] == 5


def test_explicit_reuse_and_large_ids_kept(adapters):
    model, dirs = adapters
    assert vu.load_lora(model, dirs[0], lora_request_id = 7).lora_int_id == 7
    assert vu.load_lora(model, dirs[0], lora_request_id = 7).lora_int_id == 7
    assert vu.load_lora(model, dirs[1], lora_request_id = 1_000_000).lora_int_id == 1_000_000
    auto = [vu.load_lora(model, dirs[2]).lora_int_id for _ in range(8)]
    assert len(set(auto)) == 8 and 7 not in auto and max(auto) < 1_000_000


def test_patch_for_another_model_keeps_live_request_ids(adapters, monkeypatch):
    model, dirs = adapters
    monkeypatch.setattr(vu, "_RESERVED_LORA_IDS", set())
    first = vu.load_lora(model, dirs[0]).lora_int_id
    # Another fast_inference load patches vLLM again while the first engine has this id cached.
    vu.patch_vllm()
    second = vu.load_lora(model, dirs[1]).lora_int_id
    assert first != second
    reserved = vu.load_lora(model, dirs[2], lora_request_id = second + 2).lora_int_id
    vu.patch_vllm()
    assert vu.load_lora(model, dirs[3]).lora_int_id not in {first, second, reserved}
