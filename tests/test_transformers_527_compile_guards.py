# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
    assert "get_vision_frame_lengths" in DISABLE_COMPILE_FUNCTIONS
