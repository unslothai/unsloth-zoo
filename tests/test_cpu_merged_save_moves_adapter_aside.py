# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest
import torch

from test_cpu_merged_float32 import _model


@pytest.mark.parametrize("stream", [True, False])
def test_merged_save_moves_an_earlier_adapter_aside(tmp_path, monkeypatch, stream):
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "1" if stream else "0")
    model = _model(torch.float32)
    ids = torch.tensor([[1, 5, 9, 3, 7, 2]])
    with torch.no_grad():
        live = model(input_ids = ids).logits
    reused = tmp_path / "reused"
    model.save_pretrained(reused)
    adapter = (reused / "adapter_model.safetensors").read_bytes()
    (reused / "notes.txt").write_text("mine")
    loader.save_pretrained_merged(model, str(reused), save_method = "merged_16bit", dtype = torch.float32)
    merged = AutoModelForCausalLM.from_pretrained(reused, dtype = torch.float32, local_files_only = True)
    assert not getattr(merged, "_hf_peft_config_loaded", False)
    assert merged.config._name_or_path == str(reused)
    with torch.no_grad():
        torch.testing.assert_close(merged(input_ids = ids).logits, live, rtol = 1e-4, atol = 1e-4)
    assert not (reused / "adapter_config.json").exists()
    assert (reused / "lora_adapter_before_merge" / "adapter_model.safetensors").read_bytes() == adapter
    assert (reused / "notes.txt").read_text() == "mine"
    model.save_pretrained(reused)
    loader.save_pretrained_merged(model, str(reused), save_method = "merged_16bit", dtype = torch.float32)
    assert (reused / "lora_adapter_before_merge_2" / "adapter_config.json").is_file()
    loader.save_pretrained_merged(model, str(reused), save_method = "lora")
    assert (reused / "adapter_config.json").is_file()
    assert not (reused / "lora_adapter_before_merge_3").exists()


def test_failed_merged_save_keeps_the_adapter_in_place(tmp_path, monkeypatch):
    from unsloth_zoo.cpu import loader
    model = _model(torch.float32)
    model.save_pretrained(tmp_path)

    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(loader, "_save_merged", fail)
    with pytest.raises(OSError, match = "disk full"):
        loader.save_pretrained_merged(model, str(tmp_path), save_method = "merged_16bit", dtype = torch.float32)
    assert (tmp_path / "adapter_config.json").is_file()
    assert not (tmp_path / "lora_adapter_before_merge").exists()
