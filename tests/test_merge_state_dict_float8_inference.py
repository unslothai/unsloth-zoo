# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""save_pretrained_merged after load_in_fp8: create_lora_statistics runs in inference mode, where state_dict() detaches
torchao Float8Tensor weights and raises "Cannot set version_counter for inference tensor". The key scans and the state
dict it builds must work there and keep the same keys and storage."""

import pytest
import torch

pytest.importorskip("torchao")
from torchao.quantization import Float8WeightOnlyConfig, quantize_

from unsloth_zoo import saving_utils


def _model():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(64, 64, bias = False), torch.nn.Linear(64, 32)).to(torch.bfloat16)
    try:
        quantize_(model[0], Float8WeightOnlyConfig())
    except Exception as error:
        pytest.skip(f"torchao cannot build a Float8Tensor here ({error})")
    if "Float8" not in type(model[0].weight.data).__name__:
        pytest.skip("torchao did not produce a Float8Tensor")
    return model


def test_plain_state_dict_fails_in_inference_mode():
    # The failure being fixed; if torchao stops raising, the fallback is simply never taken.
    model = _model()
    with torch.inference_mode():
        try:
            model.state_dict()
        except RuntimeError as error:
            assert "inference tensor" in str(error)
        else:
            pytest.skip("this torchao detaches Float8Tensor in inference mode")


def test_key_scan_and_state_dict_in_inference_mode():
    model = _model()
    with torch.inference_mode():
        keys = saving_utils.expand_module_keys("model", model, set())
        state = saving_utils._state_dict_tensors(model)
    assert keys == {"model.0.weight", "model.1.weight", "model.1.bias"}
    assert list(state) == ["0.weight", "1.weight", "1.bias"]
    assert "Float8" in type(state["0.weight"]).__name__
    for key, param in model.named_parameters():
        assert not isinstance(state[key], torch.nn.Parameter) and not state[key].requires_grad
    assert state["1.weight"].data_ptr() == model[1].weight.data_ptr()
    torch.testing.assert_close(state["0.weight"].dequantize(), model[0].weight.dequantize(), rtol = 0, atol = 0)


def test_plain_modules_keep_the_plain_state_dict():
    model = torch.nn.Linear(8, 4)
    with torch.inference_mode():
        state = saving_utils._state_dict_tensors(model)
    plain = model.state_dict()
    assert list(state) == list(plain)
    assert all(torch.equal(state[k], plain[k]) for k in plain)


# The 16-bit merge after load_in_fp8 reads the 16-bit source, never the torchao FP8 copy it trained on.
import json


def test_fp8_artifact_merges_onto_its_recorded_source(tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "torchao"}}))
    (tmp_path / "unsloth_fp8_source.json").write_text(json.dumps({"model_name": "org/model", "revision": None}))
    assert saving_utils._fp8_artifact_source(str(tmp_path)) == "org/model"
    assert "org/model" in capsys.readouterr().out


def test_fp8_artifact_at_a_pinned_revision_refuses(tmp_path):
    (tmp_path / "unsloth_fp8_source.json").write_text(json.dumps({"model_name": "org/model", "revision": "v1"}))
    with pytest.raises(RuntimeError, match = "revision"):
        saving_utils._fp8_artifact_source(str(tmp_path))


def test_unrecorded_torchao_copy_refuses_instead_of_writing_garbage(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "torchao"}}))
    with pytest.raises(RuntimeError, match = "torchao"):
        saving_utils._fp8_artifact_source(str(tmp_path))


@pytest.mark.parametrize("config", [{}, {"quantization_config": {"quant_method": "fp8"}}, None])
def test_other_checkpoints_and_hub_names_are_unchanged(tmp_path, config):
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    assert saving_utils._fp8_artifact_source(str(tmp_path)) == str(tmp_path)
    assert saving_utils._fp8_artifact_source("org/model") == "org/model"


@pytest.mark.parametrize("save_method", ["merged_4bit", "forced_merged_4bit"])
def test_in_place_4bit_merges_keep_the_loaded_name(tmp_path, save_method):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "torchao"}}))
    assert saving_utils._merge_source_name(str(tmp_path), save_method) == str(tmp_path)
    with pytest.raises(RuntimeError, match = "torchao"):
        saving_utils._merge_source_name(str(tmp_path), "merged_16bit")
