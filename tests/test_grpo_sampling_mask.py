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

"""GRPO scoring over vLLM's sampling_mask (TRL >= 1.18): log-probs normalised over the candidates of each token."""

import types

import pytest
import torch

import unsloth_zoo.rl_replacements as rr

VOCAB, HIDDEN = 40, 6


def _trainer(**extra):
    return types.SimpleNamespace(use_vllm = True, **extra)


def _batch(rows = 3, steps = 5, width = 7):
    torch.manual_seed(0)
    mask = torch.stack([torch.randperm(VOCAB)[:width] for _ in range(rows * steps)]).reshape(rows, steps, width)
    ids = mask[..., 0].clone()
    # Sets of different sizes, as TRL pads them; the sampled token is always a candidate.
    mask[:, 1::2, 3:] = -1
    return mask, ids


def _reference(logits, ids, mask):
    keep = torch.zeros(ids.numel(), VOCAB, dtype = torch.bool)
    for row, candidates in enumerate(mask.reshape(-1, mask.shape[-1]).tolist()):
        keep[row, [c for c in candidates if c >= 0] or slice(None)] = True
    logps = logits.reshape(-1, VOCAB).masked_fill(~keep, float("-inf")).log_softmax(-1)
    return logps.gather(-1, ids.reshape(-1, 1)).reshape(ids.shape)


@pytest.mark.parametrize("chunks", [1, 4])
@pytest.mark.parametrize("raw", [False, True])
def test_scores_and_gradients_equal_a_softmax_over_the_candidates(raw, chunks):
    mask, ids = _batch()
    support = rr.grpo_sampling_mask_support(_trainer(), mask)
    support.grid(0, ids.shape)
    hidden = torch.randn(*ids.shape, HIDDEN, requires_grad = True)
    head = torch.randn(VOCAB, HIDDEN, requires_grad = True)
    weights = torch.randn(ids.shape)
    if raw:
        got = support.raw_logps(hidden @ head.t(), ids, 0.7, chunks)
    else:
        got = support.hidden_logps(hidden, head, ids, chunks, 0.0, 0.0, 5.0, 0.7)
    grads = torch.autograd.grad((got * weights).sum(), (hidden, head))
    logits = hidden @ head.t()
    want = _reference((logits if raw else 5.0 * torch.tanh(logits / 5.0)) / 0.7, ids, mask)
    want_grads = torch.autograd.grad((want * weights).sum(), (hidden, head))
    torch.testing.assert_close(got, want, atol = 1e-5, rtol = 1e-5)
    for a, b in zip(grads, want_grads):
        torch.testing.assert_close(a, b, atol = 1e-5, rtol = 1e-4)


def test_left_packed_windows_and_packed_streams_name_the_same_candidates():
    mask, ids = _batch(rows = 2, steps = 4)
    support = rr.grpo_sampling_mask_support(_trainer(), mask)
    support.starts = torch.tensor([0, 2])  # row 1's completion starts two columns into the window
    support.grid(0, (2, 6))
    assert support.slots.tolist() == [0, 1, 2, 3, -1, -1, -1, -1, 4, 5, 6, 7]
    support.at(torch.tensor([0, 1, 1]), torch.tensor([3, 2, 5]))
    assert support.slots.tolist() == [3, 4, 7]
    support.at(1, torch.tensor([-1, 1, 2]))
    assert support.slots.tolist() == [-1, -1, 4]
    keep = support.keep(torch.tensor([0, 0, int(ids[1, 0])]), 0, VOCAB)
    assert keep[:2].all() and keep[2].nonzero()[:, 0].tolist() == sorted(mask[1, 0].tolist())
    support.select(torch.tensor([1]))  # zero-advantage rows dropped
    support.grid(0, (1, 6))
    assert support.slots.tolist() == [-1, -1, 4, 5, 6, 7]


def test_only_a_vllm_run_that_wants_it_scores_the_mask(monkeypatch):
    mask, _ = _batch()
    assert rr.grpo_sampling_mask_support(_trainer(), None) is None
    assert rr.grpo_sampling_mask_support(types.SimpleNamespace(use_vllm = False), mask) is None
    monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", "0")
    assert rr.grpo_sampling_mask_support(_trainer(), mask) is None


def test_logprobs_from_before_the_truncation_are_not_scored_over_the_mask(monkeypatch):
    from unsloth_zoo.vllm_utils import UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS as state
    monkeypatch.delenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", raising = False)
    mask = torch.zeros((1, 2, 3), dtype = torch.long)
    trainer = _trainer(_unsloth_vllm_untruncated_logprobs = True)
    monkeypatch.setitem(state, "on", True)
    monkeypatch.setitem(state, "installed", True)
    assert rr.grpo_sampling_mask_support(trainer, mask) is None
    monkeypatch.setitem(state, "on", False)
    assert rr.grpo_sampling_mask_support(trainer, mask) is not None


def test_only_banned_tokens_with_a_returned_mask_need_vllms_own_logprobs(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", raising = False)
    generation = types.SimpleNamespace(return_sampling_mask = True)
    regex = types.SimpleNamespace(vllm_structured_outputs_regex = "a", top_k = 20)
    plain = types.SimpleNamespace(top_k = 20, top_p = 0.9)
    assert rr.grpo_rollouts_need_sampling_mask(_trainer(args = regex, vllm_generation = generation))
    assert not rr.grpo_rollouts_need_sampling_mask(_trainer(args = plain, vllm_generation = generation))
    # No sets from this engine (vLLM < 0.28, fast_inference), or the user wants the full vocabulary.
    assert not rr.grpo_rollouts_need_sampling_mask(_trainer(args = regex))
    monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", "0")
    assert not rr.grpo_rollouts_need_sampling_mask(_trainer(args = regex, vllm_generation = generation))


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(4)
        self.emb = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB, bias = False)
        self.device = torch.device("cpu")

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids = None, logits_to_keep = None, **kwargs):
        self.packed = getattr(self, "packed", 0) + ("packed_seq_lengths" in kwargs)
        hidden = self.emb(input_ids)
        return types.SimpleNamespace(logits = hidden[:, -logits_to_keep:] if logits_to_keep else hidden)


def _new_logps(monkeypatch, ids, mask, advantages, mini_batch = 1, entropy = False, beta = 0.04):
    """The log-probs grpo_accumulated_loss hands the loss. Server mode, a reference model and structured outputs all
    leave the rebuilt kept set refused: the mask is used."""
    import inspect

    monkeypatch.delenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", raising = False)
    real, seen = rr.UnslothEfficientGRPO.forward, {}

    class _Loss:
        @staticmethod
        def apply(*args):
            seen["new"] = inspect.signature(real).bind(None, *args).arguments["_new_logps"]
            return (torch.zeros(()),) * 6

    monkeypatch.setattr(rr, "UnslothEfficientGRPO", _Loss)
    model = _Model()
    args = types.SimpleNamespace(
        unsloth_grpo_mini_batch = mini_batch, unsloth_logit_chunk_multiplier = 1,
        top_k = 7, top_p = 0.9, min_p = 0.0, generation_kwargs = None,
    )
    trainer = _trainer(
        args = args, model = model, processing_class = types.SimpleNamespace(pad_token_id = 0), beta = beta,
        accelerator = types.SimpleNamespace(unwrap_model = lambda m, keep_fp32_wrapper = False: m, scaler = None),
        vllm_importance_sampling_correction = False, _autocast_dtype = None, _unsloth_truncated_support_refused = True,
    )
    if entropy:
        args.top_entropy_quantile = 0.5
        trainer.get_high_entropy_mask = lambda ent, mask, q: torch.ones_like(mask, dtype = torch.bool)
    rr.grpo_accumulated_loss(
        trainer, ids, (ids != 0).long(), 3, torch.ones(len(ids), 3, dtype = torch.long), advantages, None, None,
        loss_type = "grpo", num_items_in_batch = 3 * len(ids), sampling_mask = mask,
    )
    logits = model.head(model.emb(ids[:, 2:-1]))
    return seen["new"], _reference(logits, ids[:, 3:], mask), model


@pytest.mark.parametrize("mini_batch", [1, 2])
@pytest.mark.parametrize("entropy", [False, True])
def test_grpo_loss_scores_the_candidates_of_left_padded_rows(monkeypatch, mini_batch, entropy):
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    mask, completion = _batch(rows = 2, steps = 3)
    ids = torch.cat([torch.tensor([[5, 6, 7], [0, 0, 8]]), completion.clamp_min(1)], dim = 1)
    new, want, _ = _new_logps(monkeypatch, ids, mask, torch.ones(2), mini_batch, entropy)
    # The window is 2 columns wider than the completion: row 0 (no padding) starts at column 2, row 1 at column 0.
    torch.testing.assert_close(new[0, 2:], want[0], atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(new[1, :3], want[1], atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("packing", ["0", "1"])
def test_packed_rows_and_dropped_zero_advantage_rows_keep_their_own_candidates(monkeypatch, packing):
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", packing)
    monkeypatch.delenv("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", raising = False)
    mask, completion = _batch(rows = 3, steps = 3)
    ids = torch.cat([torch.tensor([[9, 4, 3], [5, 6, 7], [0, 0, 8]]), completion.clamp_min(1)], dim = 1)
    new, want, model = _new_logps(monkeypatch, ids, mask, torch.tensor([0.0, 1.0, 1.0]), beta = 0.0)
    assert new.shape[0] == 2  # row 0 has no advantage
    assert (model.packed, getattr(model, "_unsloth_seq_packing_grad_ok", None)) == ((1, True) if packing == "1" else (0, None))
    torch.testing.assert_close(new[0, 2:], want[1], atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(new[1, :3], want[2], atol = 1e-5, rtol = 1e-5)
