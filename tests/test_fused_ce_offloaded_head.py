# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The fused cross entropy of the compiled forwards with an lm_head that accelerate keeps in RAM."""

import copy

import pytest
import torch

hooks = pytest.importorskip("accelerate.hooks")

from unsloth_zoo.fused_losses.forward_adapter import unsloth_fused_lm_head_loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_offloaded_head_gives_the_same_loss_and_gradient(dtype, bias, autocast):
    torch.manual_seed(0)
    resident = torch.nn.Linear(16, 64, bias = bias, dtype = dtype).requires_grad_(False)
    offloaded = copy.deepcopy(resident)
    weights = {key: value.clone() for key, value in offloaded.state_dict().items()}
    hooks.attach_align_device_hook(offloaded, execution_device = "cpu", offload = True, weights_map = weights)
    assert offloaded.weight.device.type == "meta"
    hidden, labels = torch.randn(2, 9, 16, dtype = dtype), torch.randint(0, 64, (2, 9))
    labels[0, :3] = -100
    results = []
    for head in (resident, offloaded):
        x = hidden.clone().requires_grad_()
        with torch.autocast("cpu", dtype = torch.bfloat16, enabled = autocast):
            loss = unsloth_fused_lm_head_loss(x, head, labels, num_items_in_batch = 15)
        loss.backward()
        results.append((loss.detach().float(), x.grad.float()))
    (a, ga), (b, gb) = results
    tolerance = 1e-5 if dtype == torch.float32 and not autocast else 2e-2
    assert torch.allclose(a, b, rtol = tolerance)
    assert (ga - gb).norm() <= tolerance * ga.norm()


def test_offloaded_head_under_a_disabled_adapter():
    peft = pytest.importorskip("peft")
    hidden, labels, losses = torch.randn(1, 9, 16), torch.randint(0, 64, (1, 9)), []
    for offload in (False, True):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(16, 64, bias = False))
        model = peft.get_peft_model(model, peft.LoraConfig(target_modules = ["0"], r = 2))
        head = model.base_model.model[0]
        if offload:
            weights = {key: value.clone() for key, value in head.base_layer.state_dict().items()}
            hooks.attach_align_device_hook(
                head.base_layer, execution_device = "cpu", offload = True, weights_map = weights)
        with model.disable_adapter(): losses.append(unsloth_fused_lm_head_loss(hidden, head, labels).float())
    assert torch.allclose(*losses, rtol = 1e-5)
