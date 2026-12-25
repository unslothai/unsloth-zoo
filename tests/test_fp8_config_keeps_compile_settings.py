# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The load_in_fp8 config must not let torchao switch torch.compile's kernel tuner on for the process. No GPU needed."""

import pytest
import torch

pytest.importorskip("torchao")


@pytest.mark.parametrize("mode", ["row", "block"])
def test_fp8_conversion_leaves_the_kernel_tuner_off(monkeypatch, mode):
    import torchao.float8.inference as hardware
    from torch._inductor import config as inductor
    from torchao.quantization import quantize_
    from unsloth_zoo.vllm_utils import _get_torchao_fp8_config

    for gate in ("is_sm_at_least_89", "is_MI300"):  # quantizing itself runs on the CPU
        monkeypatch.setattr(hardware, gate, lambda: True, raising = False)
    before, inductor.coordinate_descent_tuning = inductor.coordinate_descent_tuning, False
    layer = torch.nn.Sequential(torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16))
    try:
        quantize_(layer, _get_torchao_fp8_config(mode))
        assert type(layer[0].weight.data).__name__ == "Float8Tensor"
        assert not inductor.coordinate_descent_tuning
    finally:
        inductor.coordinate_descent_tuning = before
