# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os, sys, pytest
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import torch
from unsloth_zoo import vllm_utils as vu

@pytest.mark.parametrize("fn", ["_saved_adapter_lora_keys", "_saved_adapter_lora_tensors"])
def test_bin_refused_on_old_torch(tmp_path, monkeypatch, fn):
    torch.save({"x.lora_A.weight": torch.zeros(1)}, tmp_path / "adapter_model.bin")
    calls = []
    monkeypatch.setattr(vu.torch, "__version__", "2.5.1")
    monkeypatch.setattr(vu.torch, "load", lambda *a, **k: calls.append(a) or {})
    with pytest.raises(ValueError, match="cannot load one safely"):
        getattr(vu, fn)(str(tmp_path))
    assert calls == []

def test_bin_still_loads_on_new_torch(tmp_path, monkeypatch):
    torch.save({"x.lora_A.weight": torch.zeros(1)}, tmp_path / "adapter_model.bin")
    monkeypatch.setattr(vu.torch, "__version__", "2.6.0")
    assert vu._saved_adapter_lora_keys(str(tmp_path)) == ["x.lora_A.weight"]
