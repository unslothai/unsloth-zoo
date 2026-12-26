# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def _reject(cfg):
    from unsloth_zoo.mlx.loader import _reject_unsupported_hf_quantization_fields
    return _reject_unsupported_hf_quantization_fields(cfg)


@pytest.mark.parametrize("cfg", [
    {}, {"load_in_4bit": True},
    {"bnb_4bit_use_double_quant": True},
    {"bnb_4bit_use_double_quant": False},
    {"bnb_4bit_use_double_quant": None},
])
def test_double_quant_accepted(cfg):
    _reject(cfg)


@pytest.mark.parametrize("bad", ["true", 0, 1, 1.0, []])
def test_non_bool_double_quant_rejected(bad):
    """0/1 are ints, not bools."""
    with pytest.raises(ValueError, match="bnb_4bit_use_double_quant"):
        _reject({"bnb_4bit_use_double_quant": bad})


@pytest.mark.parametrize("field,value", [
    ("bnb_4bit_quant_type", "nf4"),
    ("bnb_4bit_compute_dtype", "float16"),
    ("bnb_4bit_quant_storage", "float16"),
    ("llm_int8_threshold", 3.0),
    ("llm_int8_enable_fp32_cpu_offload", True),
])
def test_other_fields_still_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        _reject({field: value})


def test_double_quant_not_blamed_for_another_field():
    with pytest.raises(ValueError) as exc:
        _reject({"bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True})
    assert "bnb_4bit_use_double_quant" not in str(exc.value)
