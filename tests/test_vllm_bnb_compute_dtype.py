# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

from unsloth_zoo import vllm_utils
ENV = "UNSLOTH_bnb_4bit_compute_dtype"


def _resolve_bnb_compute_dtype(kwargs):
    return vllm_utils._resolve_bnb_compute_dtype(kwargs)


@pytest.mark.parametrize("bf16, expected", [(True, "bfloat16"), (False, "float16")])
def test_no_kwargs_falls_back_to_the_gpu_dtype(monkeypatch, bf16, expected):
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(vllm_utils, "device_is_bf16_supported", lambda: bf16)
    assert _resolve_bnb_compute_dtype({}) == expected


def test_env_override_wins(monkeypatch):
    monkeypatch.setenv(ENV, "float16")
    monkeypatch.setattr(vllm_utils, "device_is_bf16_supported", lambda: True)
    assert _resolve_bnb_compute_dtype({}) == "float16"
    assert _resolve_bnb_compute_dtype({"bnb_4bit_compute_dtype": "float32"}) == "float16"


def test_checkpoint_dtype_kept_without_override(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(vllm_utils, "device_is_bf16_supported", lambda: True)
    assert _resolve_bnb_compute_dtype({"bnb_4bit_compute_dtype": "float32"}) == "float32"


def test_patched_config_builds_with_no_kwargs(monkeypatch):
    if getattr(vllm_utils, "_vllm_bnb", None) is None:
        pytest.skip("vLLM bitsandbytes (in tree or vllm-bnb-plugin) not installed")
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(vllm_utils, "device_is_bf16_supported", lambda: False, raising = False)
    config = vllm_utils.BitsAndBytesConfig()
    assert config.bnb_4bit_compute_dtype == "float16"
