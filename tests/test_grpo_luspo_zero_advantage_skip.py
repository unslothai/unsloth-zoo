# SPDX-License-Identifier: AGPL-3.0-or-later
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""GRPO loss_type="luspo" takes the zero-advantage row skip with identical loss and gradients."""
import sys
from pathlib import Path

import pytest
import torch

import unsloth_zoo.rl_replacements as rr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_grpo_zero_advantage_skip as h  # noqa: E402


@pytest.fixture(autouse = True)
def _log_prob_route(monkeypatch):
    import unsloth_zoo.fused_losses.fused_grpo as _fused_grpo
    monkeypatch.setattr(_fused_grpo, "GRPO_FWD_GRAD", False)


def _run(monkeypatch, skip, level, is_mode, old):
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "0")
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "0")
    monkeypatch.setenv("UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE", "1" if skip else "0")
    model = h._Model()
    model.train(True)
    trainer = h._trainer(model, beta = 0.0, entropy_coef = 0.0, use_vllm = True, correction = True, is_mode = is_mode)
    calls = []

    def spy(new, *args):
        calls.append(new.shape[0])
        return h._APPLY(new, *args)
    monkeypatch.setattr(rr.UnslothEfficientGRPO, "apply", spy)
    mask = (h._IDS[:, -h._COMPLETION:] != 0).long()
    kwargs = dict(loss_type = "luspo", importance_sampling_level = level, sampling_per_token_logps = h._sampling(),
                  max_completion_length = 8, num_items_in_batch = mask.sum().float(),
                  current_gradient_accumulation_steps = 2, epsilon_low = h.EPS_LOW, epsilon_high = h.EPS_HIGH)
    out = rr.grpo_accumulated_loss(trainer, h._IDS, (h._IDS != 0).long(), h._COMPLETION, mask, h._ADV, old, None, **kwargs)
    out[0].backward()
    grads = {n: None if p.grad is None else p.grad.detach().clone() for n, p in model.named_parameters()}
    return out, grads, calls, trainer


@pytest.mark.parametrize("level", ["sequence", "token"])
@pytest.mark.parametrize("is_mode", ["token_truncate", "sequence_mask"])
def test_luspo_skips_zero_advantage_rows_with_identical_loss_and_grads(monkeypatch, level, is_mode):
    old = h._score_old(h._Model())
    base, base_grads, base_calls, _ = _run(monkeypatch, False, level, is_mode, old)
    head, head_grads, head_calls, trainer = _run(monkeypatch, True, level, is_mode, old)
    print(f"luspo level={level} is_mode={is_mode}: forward rows no-skip {base_calls} skip {head_calls}, "
          f"loss {base[0].item():.9f} vs {head[0].item():.9f}")
    assert base_calls == [6]
    assert head_calls == [2], "luspo did not take the zero-advantage row skip"
    h._assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)
    assert any(g.abs().sum() > 0 for g in head_grads.values())
