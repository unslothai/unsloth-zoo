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

"""get_quant_type reads the method from a config object as well as from a checkpoint's dict."""
from types import SimpleNamespace

import pytest
from transformers import BitsAndBytesConfig, FineGrainedFP8Config

from unsloth_zoo.utils import get_quant_type


@pytest.mark.parametrize("quantization_config, expected", [
    ({"quant_method": "bitsandbytes", "load_in_4bit": True}, "bitsandbytes"),
    ({"quant_method": "fp8"}, "fp8"),
    (BitsAndBytesConfig(load_in_4bit = True), "bitsandbytes"),
    (FineGrainedFP8Config(), "fp8"),
    (None, None),
    ({}, None),
])
def test_get_quant_type_reads_dict_and_config_object(quantization_config, expected):
    quant_type = get_quant_type(SimpleNamespace(quantization_config = quantization_config))
    assert quant_type == expected
    # A plain string: it must also hit set and dict lookups, which the enum would miss.
    assert quant_type is None or type(quant_type) is str
    assert get_quant_type(SimpleNamespace()) is None


@pytest.mark.parametrize("quantization_config", [
    BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = True),
    FineGrainedFP8Config(),
])
def test_converter_reads_a_config_object_by_key(quantization_config):
    from unsloth_zoo.vllm_utils import _quantization_config_as_dict
    as_dict = _quantization_config_as_dict(quantization_config)
    if get_quant_type(SimpleNamespace(quantization_config = quantization_config)) == "bitsandbytes":
        assert as_dict["bnb_4bit_quant_type"] == "nf4"
        assert as_dict["bnb_4bit_use_double_quant"] is True
        assert as_dict["bnb_4bit_quant_storage"] == "uint8"
    else:
        assert as_dict["activation_scheme"] == "dynamic"
        assert tuple(as_dict["weight_block_size"]) == (128, 128)


def test_converter_keeps_a_dict_or_missing_config():
    from unsloth_zoo.vllm_utils import _quantization_config_as_dict
    checkpoint = {"quant_method": "fp8", "activation_scheme": "dynamic"}
    assert _quantization_config_as_dict(checkpoint) is checkpoint
    assert _quantization_config_as_dict({}) == {}
    assert _quantization_config_as_dict(None) is None
