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
