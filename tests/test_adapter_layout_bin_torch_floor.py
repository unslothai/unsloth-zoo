# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The CPU loader reads a LoRA's layer names first; torch < 2.6 must refuse adapter_model.bin there."""

import os

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import torch
from unsloth_zoo import peft_utils

KEY = "base_model.model.x.lora_A.weight"


@pytest.fixture
def loads(monkeypatch):
    calls = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    return calls


@pytest.mark.parametrize("hub", (False, True))
def test_bin_refused_on_old_torch(tmp_path, monkeypatch, loads, hub):
    path = tmp_path / "adapter_model.bin"
    torch.save({KEY: torch.zeros(1)}, path)
    name = str(tmp_path)
    if hub:
        import huggingface_hub
        from huggingface_hub.errors import EntryNotFoundError

        def download(repo, filename, **kwargs):
            if filename.endswith(".bin"):
                return str(path)
            raise EntryNotFoundError("missing")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
        name = "someone/lora"
    monkeypatch.setattr(torch, "__version__", "2.5.1")
    with pytest.raises(ValueError, match = "cannot load one safely"):
        peft_utils.adapter_layout_kwargs(torch.nn.Linear(1, 1), name)
    assert loads == []


def test_bin_still_read_on_new_torch(tmp_path, monkeypatch, loads):
    torch.save({KEY: torch.zeros(1)}, tmp_path / "adapter_model.bin")
    monkeypatch.setattr(torch, "__version__", "2.6.0")
    assert peft_utils._saved_adapter_keys(str(tmp_path)) == ["x.lora_A.weight"]
    assert len(loads) == 1


def test_safetensors_preferred_on_old_torch(tmp_path, monkeypatch, loads):
    from safetensors.torch import save_file

    save_file({KEY: torch.zeros(1)}, tmp_path / "adapter_model.safetensors")
    torch.save({KEY: torch.zeros(1)}, tmp_path / "adapter_model.bin")
    monkeypatch.setattr(torch, "__version__", "2.5.1")
    assert peft_utils._saved_adapter_keys(str(tmp_path)) == ["x.lora_A.weight"]
    assert loads == []
