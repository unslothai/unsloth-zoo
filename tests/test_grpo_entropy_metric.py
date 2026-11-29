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

"""TRL logs the policy entropy as `entropy`. grpo_accumulated_loss leaves its masked mean on the trainer
whenever the loss already scored the entropies (entropy bonus / top_entropy_quantile), and only then:
the default path scores no entropies, so logging it there would cost another vocab pass."""
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import unsloth_zoo.rl_replacements as rr

HIDDEN, VOCAB = 4, 16
# Uneven completion lengths: pad id 0 after the last real completion token.
IDS = torch.tensor([[1, 2, 3, 4, 0], [1, 2, 6, 0, 0]])
MASK = torch.tensor([[1, 1, 0], [1, 0, 0]])


class _RawLogitsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(4)
        self.emb = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB, bias = False)
        self.device = torch.device("cpu")

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids = None, logits_to_keep = None, **kwargs):
        logits = self.head(self.emb(input_ids))
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return types.SimpleNamespace(logits = logits)


class _VocabOps(TorchDispatchMode):
    """Counts the ops that read or write a tensor with a vocab-sized last dim."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        tensors = [x for x in torch.utils._pytree.tree_leaves((args, kwargs, out)) if torch.is_tensor(x)]
        if any(t.dim() >= 1 and t.shape[-1] == VOCAB for t in tensors):
            self.count += 1
        return out


def _run(monkeypatch, quantile, coef):
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "0")
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "0")
    monkeypatch.setattr(rr.chunked_hidden_states_selective_log_softmax_recompute, "_use_compiled", False, raising = False)

    class _Loss:
        @staticmethod
        def apply(*args):
            zero = torch.zeros(())
            return zero, zero, zero, zero, zero, zero

    monkeypatch.setattr(rr, "UnslothEfficientGRPO", _Loss)
    monkeypatch.setattr(rr, "UnslothGRPOEntropyBonus", types.SimpleNamespace(apply = lambda *a: torch.zeros(())), raising = False)
    args = types.SimpleNamespace(
        unsloth_grpo_mini_batch = 1, unsloth_logit_chunk_multiplier = 1, top_entropy_quantile = quantile,
        entropy_coef = coef,
    )
    model = _RawLogitsModel()
    trainer = types.SimpleNamespace(
        args = args, model = model, processing_class = types.SimpleNamespace(pad_token_id = 0),
        accelerator = types.SimpleNamespace(unwrap_model = lambda m, keep_fp32_wrapper = False: m, scaler = None),
        use_vllm = False, beta = 0.0, vllm_importance_sampling_correction = False, _autocast_dtype = None,
        get_high_entropy_mask = lambda ent, mask, q: torch.ones_like(mask, dtype = torch.bool),
        _metrics = {"train": {}, "eval": {}}, control = types.SimpleNamespace(should_evaluate = False),
    )
    ids = IDS
    counter = _VocabOps()
    with counter:
        rr.grpo_accumulated_loss(
            trainer, ids, torch.ones_like(ids), 3, MASK, torch.ones(2), None, None,
            loss_type = "grpo", num_items_in_batch = int(MASK.sum()),
        )
    with torch.no_grad():
        logits = model(IDS, logits_to_keep = 4).logits[:, :-1].float()
        log_p = logits.log_softmax(-1)
        entropies = -(log_p.exp() * log_p).sum(-1)
    want = (entropies * MASK).sum() / MASK.sum()
    return trainer, want, counter.count


@pytest.mark.parametrize("quantile, coef", [(0.5, 0.0), (1.0, 0.1), (0.2, 0.05)])
def test_entropy_mean_is_handed_to_compute_loss_when_already_scored(monkeypatch, quantile, coef):
    trainer, want, _ = _run(monkeypatch, quantile, coef)
    got = getattr(trainer, "_unsloth_grpo_entropy_mean", None)
    assert got is not None, "the loss scored entropies but left no entropy metric"
    assert got.requires_grad is False
    # TRL: masked mean over the completion tokens, the fully masked tail columns left out.
    torch.testing.assert_close(got.double(), want.double(), rtol = 1e-6, atol = 1e-6)


def test_default_path_scores_no_entropy_and_logs_none(monkeypatch):
    trainer, _, default_vocab_ops = _run(monkeypatch, quantile = 1.0, coef = 0.0)
    assert getattr(trainer, "_unsloth_grpo_entropy_mean", None) is None
    # The metric rides on the entropy pass, never adds one: the mask path's extra vocab ops are its own
    # entropy scoring, the same count with or without the metric.
    _, _, mask_vocab_ops = _run(monkeypatch, quantile = 0.5, coef = 0.0)
    assert mask_vocab_ops > default_vocab_ops
