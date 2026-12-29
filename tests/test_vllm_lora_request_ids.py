# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import pathlib
import subprocess
import sys
import types

import pytest

import unsloth_zoo.vllm_utils as vu


class _Request:
    def __init__(self, lora_name, lora_int_id, lora_path = None):
        self.lora_name, self.lora_int_id, self.lora_path = lora_name, lora_int_id, lora_path


@pytest.fixture
def adapters(tmp_path, monkeypatch):
    for name in ("vllm", "vllm.lora"):
        if name not in sys.modules: monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", types.SimpleNamespace(LoRARequest = _Request))
    # patch_vllm's own patches would outlive the test.
    for name in [n for n in vars(vu) if n.startswith("patch_") and n != "patch_vllm"]:
        monkeypatch.setattr(vu, name, lambda *a, **k: None)
    monkeypatch.setattr(vu, "vllm_lora_add", types.SimpleNamespace(install = lambda: None))
    for name in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_LOGGING_LEVEL"): monkeypatch.setenv(name, "0")
    monkeypatch.setenv("UNSLOTH_VLLM_STANDBY", "0")
    monkeypatch.setattr(vu, "_saved_adapter_merged_request", lambda *a, **k: None)
    monkeypatch.setattr(vu, "_check_lora_rank_fits", lambda *a, **k: None)
    monkeypatch.setattr(vu, "_saved_adapter_lora_keys", lambda *a, **k: [])
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 1, raising = False)
    monkeypatch.setattr(vu, "_RESERVED_LORA_IDS", set())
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


def test_patch_for_another_model_keeps_live_request_ids(adapters):
    model, dirs = adapters
    first = vu.load_lora(model, dirs[0]).lora_int_id
    # Another fast_inference load patches vLLM again while the first engine has this id cached.
    vu.patch_vllm()
    second = vu.load_lora(model, dirs[1]).lora_int_id
    assert first != second
    reserved = vu.load_lora(model, dirs[2], lora_request_id = second + 2).lora_int_id
    vu.patch_vllm()
    assert vu.load_lora(model, dirs[3]).lora_int_id not in {first, second, reserved}


def test_module_reload_keeps_live_request_ids():
    code = (
        "import importlib, unsloth_zoo.vllm_utils as vu\n"
        "vu.LORA_REQUEST_ID = 7; vu._RESERVED_LORA_IDS.add(7)\n"
        "importlib.reload(vu)\n"
        "assert vu._next_auto_lora_id() == 8, vu.LORA_REQUEST_ID\n"
    )
    root = str(pathlib.Path(__file__).resolve().parents[1])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_ALLOW_CPU = "1", UNSLOTH_IS_PRESENT = "1",
               PYTHONPATH = os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    assert r.returncode == 0, r.stderr[-3000:]
