# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""GRPO on several GPUs with a trained lm_head: its gradient is added in place where Unsloth averages the gradients itself."""

import contextlib
import dataclasses
import datetime
import types

import pytest
import torch
import torch.distributed as dist
from _rendezvous_port import free_port

import unsloth_zoo.fused_losses.fused_linear as fl
import unsloth_zoo.rl_replacements as _rl

HIDDEN, VOCAB, ROWS = 16, 64, 4


@pytest.fixture
def gloo():
    dist.init_process_group(
        "gloo", init_method = f"tcp://127.0.0.1:{free_port()}", rank = 0, world_size = 1,
        timeout = datetime.timedelta(seconds = 60),
    )
    yield
    dist.destroy_process_group()


@dataclasses.dataclass
class _Output:  # DDP finds the tensors of a dataclass, not of a SimpleNamespace.
    logits: torch.Tensor


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(VOCAB + 1, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB, bias = False)
        self.device = torch.device("cpu")

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids = None, attention_mask = None, logits_to_keep = None, **kwargs):
        hidden = self.emb(input_ids)
        return _Output(hidden[:, -logits_to_keep:] if logits_to_keep else hidden)


def _wrapped(forward_with_grad = False):
    ddp = torch.nn.parallel.DistributedDataParallel(_Model())
    # Set by Unsloth's GRPO training step: False = the loss did not go through DDP's forward.
    ddp._unsloth_ddp_forward_with_grad = forward_with_grad
    return ddp


def _gradients(monkeypatch, inplace, ddp, permission):
    monkeypatch.setattr(fl, "_HEAD_DEVICES", ("cuda", "cpu"))
    monkeypatch.setattr(fl, "_HEAD_INPLACE", inplace)
    weight = torch.nn.Parameter(ddp.module.head.weight.detach().clone())
    g = torch.Generator().manual_seed(1)
    hidden, targets = torch.randn(40, HIDDEN, generator = g), torch.randint(0, VOCAB, (40,), generator = g)
    before = fl.CALLS["lp_head_inplace"]
    for step in range(3):
        token = fl._GRPO_MANUAL_DDP.set((weight, ddp) if permission else None)
        try:
            score = fl.fused_linear_logprobs(hidden * (1 + step), weight, targets).sum()
        finally:
            fl._GRPO_MANUAL_DDP.reset(token)
        score.backward()
    return weight.grad, fl.CALLS["lp_head_inplace"] - before


def test_accumulation_adds_to_the_same_gradient(monkeypatch, gloo):
    ddp = _wrapped()
    want, none = _gradients(monkeypatch, False, ddp, True)
    got, added = _gradients(monkeypatch, True, ddp, True)
    assert (none, added) == (0, 2) and torch.equal(got, want) and want.abs().max() > 0


def test_ddps_own_reducer_still_gets_the_gradient(monkeypatch, gloo):
    ddp = _wrapped(forward_with_grad = True)
    assert _gradients(monkeypatch, True, ddp, True)[1] == 0
    assert _gradients(monkeypatch, True, _wrapped(), False)[1] == 0


@pytest.mark.parametrize("ddp_args", [{}, {"static_graph": True}, {"find_unused_parameters": True}])
def test_tied_head_with_a_second_loss_and_no_sync(monkeypatch, gloo, ddp_args):
    monkeypatch.setattr(fl, "_HEAD_DEVICES", ("cuda", "cpu"))
    ids = torch.randint(0, VOCAB, (24,), generator = torch.Generator().manual_seed(1))

    def run(inplace):
        monkeypatch.setattr(fl, "_HEAD_INPLACE", inplace)
        model = _Model()
        model.emb = torch.nn.Embedding(VOCAB, HIDDEN)
        weight = model.head.weight = model.emb.weight
        ddp = torch.nn.parallel.DistributedDataParallel(model, **ddp_args)
        ddp._unsloth_ddp_forward_with_grad = False
        before = fl.CALLS["lp_head_inplace"]

        def loss(step):
            token = fl._GRPO_MANUAL_DDP.set((weight, ddp))
            try:
                hidden = model.emb(ids) * (1 + step)
                score = fl.fused_linear_logprobs(hidden, weight, ids.flip(0)).sum()
                second = fl.fused_linear_logprobs(hidden.tanh(), weight, ids).square().mean()
            finally:
                fl._GRPO_MANUAL_DDP.reset(token)
            return score + second + (hidden @ weight.T).logsumexp(-1).mean()

        for step in range(3):
            if step < 2:
                with ddp.no_sync():
                    loss(step).backward()
            else:
                loss(step).backward()
        grad, added = weight.grad.clone(), fl.CALLS["lp_head_inplace"] - before
        # The flag is read again in the backward, so a permission given earlier no longer counts.
        late = loss(3)
        ddp._unsloth_ddp_forward_with_grad = True
        late.backward()
        # DDP's own reducer still works afterwards.
        ddp(ids[None]).logits.sum().backward()
        assert fl.CALLS["lp_head_inplace"] - before == added
        return grad, weight.grad, added

    want, want_after, none = run(False)
    got, got_after, added = run(True)
    assert (none, added) == (0, 4) and want.abs().max() > 0
    torch.testing.assert_close(got, want)
    torch.testing.assert_close(got_after, want_after)


# forward_with_grad None: an older Unsloth that never sets the flag.
@pytest.mark.parametrize("forward_with_grad,wrapped_step,train_head,allowed", [
    (False, True, True, True), (True, True, True, False), (None, True, True, False), (False, False, True, False),
    (False, None, True, False), (False, True, False, False)])
@pytest.mark.parametrize("fails", [False, True])
def test_grpo_allows_it_for_its_own_head_only(
    monkeypatch, gloo, forward_with_grad, wrapped_step, train_head, allowed, fails,
):
    for name in ("UNSLOTH_GRPO_SEQ_PACKING", "UNSLOTH_GRPO_PREFIX_GROUPER", "UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE"):
        monkeypatch.setenv(name, "0")
    ddp, seen = _wrapped(forward_with_grad), []
    if forward_with_grad is None:
        del ddp._unsloth_ddp_forward_with_grad
    ddp.module.head.requires_grad_(train_head)

    class _Loss:
        @staticmethod
        def apply(new_logps, *args):
            seen.append(fl._GRPO_MANUAL_DDP.get())
            if fails:
                raise KeyboardInterrupt
            return (torch.zeros(()),) * 6

    monkeypatch.setattr(_rl, "UnslothEfficientGRPO", _Loss)

    def training_step():
        pass

    if wrapped_step is not None:
        training_step._unsloth_grpo_ddp_sync_wrapped = wrapped_step
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(unsloth_grpo_mini_batch = ROWS, unsloth_logit_chunk_multiplier = 1),
        processing_class = types.SimpleNamespace(pad_token_id = 0),
        model = ddp.module, model_wrapped = ddp, training_step = training_step,
        accelerator = types.SimpleNamespace(unwrap_model = lambda m, keep_fp32_wrapper = False: m, scaler = None),
        use_vllm = False, beta = 0.0, _autocast_dtype = torch.float32,
    )
    ids = torch.randint(1, VOCAB, (ROWS, 6), generator = torch.Generator().manual_seed(0))
    with pytest.raises(KeyboardInterrupt) if fails else contextlib.nullcontext():
        _rl.grpo_accumulated_loss(
            trainer, ids, torch.ones_like(ids), 3, torch.ones(ROWS, 3, dtype = torch.long), torch.zeros(ROWS), None,
            None, loss_type = "dapo", num_items_in_batch = 3 * ROWS,
        )
    assert len(seen) == 1 and fl._GRPO_MANUAL_DDP.get() is None
    if allowed:
        assert seen[0][0] is ddp.module.head.weight and seen[0][1] is ddp
    else:
        assert seen[0] is None
