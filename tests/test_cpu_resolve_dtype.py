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


"""CPU _resolve_dtype: dtype names are case-insensitive and unknown names raise instead of silently using the default."""

import pytest
import torch

from unsloth_zoo.cpu.loader import _resolve_dtype


@pytest.mark.parametrize(
    "name, expected",
    [
        ("float32", torch.float32),
        ("Float32", torch.float32),
        ("FLOAT32", torch.float32),
        ("torch.float32", torch.float32),
        (" Float32 ", torch.float32),
        ("Torch.Float64", torch.float64),
        ("Float64", torch.float64),
    ],
)
def test_string_dtype_is_case_insensitive(name, expected):
    # float64 is never the default, so a fall-through to the default shows up on any CPU.
    assert _resolve_dtype(name) is expected


def test_bfloat16_name_is_case_insensitive():
    assert _resolve_dtype("BFLOAT16") is _resolve_dtype("bfloat16")


@pytest.mark.parametrize("bad", ["bogus", "flaot32", "Tensor", "nn", "", 32])
def test_unknown_dtype_raises(bad):
    with pytest.raises(ValueError, match = "unknown dtype"):
        _resolve_dtype(bad)


def test_none_and_torch_dtype_unchanged():
    assert _resolve_dtype(None) in (torch.bfloat16, torch.float32)
    assert _resolve_dtype(torch.float64) is torch.float64
