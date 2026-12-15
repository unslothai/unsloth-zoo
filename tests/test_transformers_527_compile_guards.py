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

"""transformers 5.25 - 5.27 renames that silently turned off Inkling 2 / LLaVA-OneVision-1.5 compile guards (CPU)."""

import torch

from unsloth_zoo.compiler import DISABLE_COMPILE_FUNCTIONS
from unsloth_zoo.temporary_patches import inkling2 as patch


class _UnweightedRMSNorm(torch.nn.Module):
    def __init__(self, eps, name):
        super().__init__()
        setattr(self, name, eps)


class _Residual(torch.nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.query = torch.nn.Parameter(torch.zeros(8))
        self.norm = norm


def _eps(name):
    module = _Residual(_UnweightedRMSNorm(1e-6, name))
    args = (torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 8))
    return patch._residual_op_eps(module, args)


def test_residual_op_reads_eps_under_both_attribute_names():
    if patch._RESIDUAL_OP is None:
        assert _eps("eps") is None and _eps("variance_epsilon") is None
        return
    assert _eps("eps") == 1e-6                  # transformers 5.24
    assert _eps("variance_epsilon") == 1e-6     # transformers 5.25+
    assert _eps("something_else") is None


def test_llava_onevision_1_5_frame_lengths_stay_eager():
    # repeat_interleave(...).tolist() cannot be traced with fullgraph = True.
    assert "get_vision_frame_lengths" in DISABLE_COMPILE_FUNCTIONS
