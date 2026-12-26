# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import torch

from unsloth_zoo.fused_losses import chunked_logprob as cl


def test_staging_tensor_is_on_the_cpu_under_another_default_device():
    previous = torch.get_default_device()
    torch.set_default_device("meta")
    try:
        out = cl._device_scalars([1.0, 2.0, 0.5], torch.device("cpu"))
    finally:
        torch.set_default_device(previous)
    assert out.device.type == "cpu"
    assert out.tolist() == [1.0, 2.0, 0.5]
