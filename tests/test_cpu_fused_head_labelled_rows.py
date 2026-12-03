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

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


def _trl_utils():
    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head") or not hasattr(trl_utils, "_use_triton"):
        pytest.skip(reason = "TRL < 1.18: fused LM head has no labelled-row compaction switch")
    return trl_utils


def _original(fn):
    while getattr(fn, "_unsloth_cpu_compact", False):
        fn = fn.__wrapped__
    return fn


def test_cpu_and_mps_compact_accelerators_unchanged(monkeypatch):
    trl_utils = _trl_utils()
    from unsloth_zoo.cpu import ops
    original = _original(trl_utils._use_triton)
    monkeypatch.setattr(trl_utils, "_use_triton", original)
    assert ops.patch_trl_fused_lm_head() is True
    assert ops.patch_trl_fused_lm_head() is True
    patched = trl_utils._use_triton
    assert patched.__wrapped__ is original
    assert patched(torch.device("cpu")) and patched(torch.device("mps"))
    for device in ("cuda", "xpu", "meta"):
        assert patched(torch.device(device)) == original(torch.device(device))
    monkeypatch.setattr(trl_utils, "_use_triton", original)
    monkeypatch.setenv("UNSLOTH_CPU_COMPACT_HEAD_ROWS", "0")
    ops.patch_trl_fused_lm_head()
    assert trl_utils._use_triton is original


@pytest.mark.parametrize("outputs", [("log_probs",), ("log_probs", "entropy")])
def test_fused_head_scores_only_labelled_rows_with_identical_results(monkeypatch, outputs):
    trl_utils = _trl_utils()
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import ops
    original = _original(trl_utils._use_triton)
    monkeypatch.setattr(trl_utils, "_use_triton", original)
    monkeypatch.delenv("UNSLOTH_CPU_COMPACT_HEAD_ROWS", raising = False)
    assert ops.patch_trl_fused_lm_head() is True
    compact = trl_utils._use_triton
    rows = []
    scorer = ops.cpu_chunked_log_probs

    def counting(hidden, *args, **kwargs):
        rows.append(hidden.shape[0])
        return scorer(hidden, *args, **kwargs)

    monkeypatch.setattr(ops, "cpu_chunked_log_probs", counting)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(tiny_snapshot(), dtype = torch.float32)
    trl_utils.add_fused_lm_head(model, outputs = outputs)
    # GRPO-shaped: unlabelled prompt and padding rows.
    ids = torch.randint(5, model.config.vocab_size - 5, (3, 14))
    attention = torch.ones_like(ids)
    attention[1, 11:] = 0
    attention[2, 8:] = 0
    labels = ids.masked_fill(attention == 0, -100)
    labels[:, :6] = -100
    mask = labels[:, 1:] != -100

    def run(use_triton):
        monkeypatch.setattr(trl_utils, "_use_triton", use_triton)
        model.zero_grad(set_to_none = True)
        rows.clear()
        out = model(input_ids = ids, attention_mask = attention, labels = labels, fused_lm_head = True)
        loss = -(out.log_probs * mask).sum()
        if "entropy" in outputs:
            loss = loss + (out.entropy * mask).sum()
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return list(rows), out, grads

    rows_all, out_all, grads_all = run(original)
    rows_kept, out_kept, grads_kept = run(compact)
    assert sum(rows_all) == mask.numel() and sum(rows_kept) == int(mask.sum()) < mask.numel()
    # Fewer rows change the BLAS blocking (Accelerate on macOS), so float32 matches to rounding, not bitwise.
    torch.testing.assert_close(out_kept.log_probs[mask], out_all.log_probs[mask], rtol = 1e-5, atol = 1e-5)
    assert torch.count_nonzero(out_kept.log_probs[~mask]) == 0
    if "entropy" in outputs:
        torch.testing.assert_close(out_kept.entropy[mask], out_all.entropy[mask], rtol = 1e-5, atol = 1e-5)
    assert grads_kept.keys() == grads_all.keys() and len(grads_all) > 0
    for name in grads_all:
        torch.testing.assert_close(grads_kept[name], grads_all[name], rtol = 1e-4, atol = 1e-5)


def test_all_unlabelled_microbatch_backward(monkeypatch):
    trl_utils = _trl_utils()
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import ops
    monkeypatch.setattr(trl_utils, "_use_triton", _original(trl_utils._use_triton))
    monkeypatch.delenv("UNSLOTH_CPU_COMPACT_HEAD_ROWS", raising = False)
    assert ops.patch_trl_fused_lm_head() is True
    model = AutoModelForCausalLM.from_pretrained(tiny_snapshot(), dtype = torch.float32)
    trl_utils.add_fused_lm_head(model, outputs = ("log_probs", "entropy"))
    ids = torch.randint(5, model.config.vocab_size - 5, (2, 9))
    out = model(input_ids = ids, labels = torch.full_like(ids, -100), fused_lm_head = True)
    (out.loss + out.entropy.sum()).backward()
    assert out.loss.item() == 0 and torch.count_nonzero(out.log_probs) == 0


def test_zero_rows_give_the_bias_a_zero_grad():
    from unsloth_zoo.cpu import ops
    hidden = torch.zeros(0, 8, requires_grad = True)
    weight = torch.randn(16, 8, requires_grad = True)
    bias = torch.randn(16, requires_grad = True)
    out = ops.cpu_chunked_log_probs(hidden, weight, bias, torch.zeros(0, dtype = torch.long), 1.0, 4)
    (out[0].sum() + out[1].sum()).backward()
    assert bias.grad is not None and torch.count_nonzero(bias.grad) == 0
    assert weight.grad is not None and torch.count_nonzero(weight.grad) == 0


def _distillation_module():
    pytest.importorskip("trl")
    try:
        import trl.trainer.distillation_trainer as distillation
    except Exception as error:
        pytest.skip(reason = f"TRL without DistillationTrainer: {error}")
    if not hasattr(distillation, "_chunked_divergence_loss") or not hasattr(distillation, "_use_triton"):
        pytest.skip(reason = "TRL DistillationTrainer has no labelled-row compaction switch")
    return distillation


def test_distillation_loss_scores_only_labelled_rows_with_identical_results(monkeypatch):
    distillation = _distillation_module()
    from trl.kernels import chunked_logprob
    from unsloth_zoo.cpu import ops
    original = _original(distillation._use_triton)
    monkeypatch.setattr(distillation, "_use_triton", original)
    monkeypatch.delenv("UNSLOTH_CPU_COMPACT_HEAD_ROWS", raising = False)
    ops.patch_trl_fused_lm_head()
    compact = distillation._use_triton
    assert getattr(compact, "_unsloth_cpu_compact", False) and compact.__wrapped__ is original
    assert compact(torch.device("cpu")) and compact(torch.device("mps"))
    for device in ("cuda", "xpu", "meta"):
        assert compact(torch.device(device)) == original(torch.device(device))
    # The divergence kernels keep their own Triton-or-torch choice.
    assert chunked_logprob._use_triton is original

    rows = []
    kernel = distillation.ChunkedDivergenceFunction

    class Counting:
        @staticmethod
        def apply(h_s, *args):
            rows.append(h_s.shape[0])
            return kernel.apply(h_s, *args)

    monkeypatch.setattr(distillation, "ChunkedDivergenceFunction", Counting)
    torch.manual_seed(0)
    batch, seq, hidden, vocab = 3, 14, 16, 48
    h_s = torch.randn(batch, seq, hidden, requires_grad = True)
    h_t = torch.randn(batch, seq, hidden + 8)
    w_s = torch.randn(vocab, hidden, requires_grad = True)
    w_t = torch.randn(vocab, hidden + 8)
    # Distillation-shaped: prompt rows and right padding carry no completion.
    mask = torch.ones(batch, seq, dtype = torch.long)
    mask[:, :6] = 0
    mask[1, 11:] = 0
    mask[2, 8:] = 0

    def run(use_triton):
        monkeypatch.setattr(distillation, "_use_triton", use_triton)
        rows.clear()
        h_s.grad = w_s.grad = None
        loss, entropy, n_valid = distillation._chunked_divergence_loss(
            student_hidden_states = h_s, teacher_hidden_states = h_t, student_lm_head_weight = w_s,
            teacher_lm_head_weight = w_t, completion_mask = mask, beta = 0.5,
        )
        loss.backward()
        return list(rows), loss.detach(), entropy.detach(), int(n_valid), h_s.grad.clone(), w_s.grad.clone()

    rows_all, *full = run(original)
    rows_kept, *kept = run(compact)
    assert rows_all == [mask.numel()] and rows_kept == [int(mask.sum())] and rows_kept[0] < rows_all[0]
    assert kept[2] == full[2]
    for a, b in zip(kept[:2] + kept[3:], full[:2] + full[3:]):
        torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-6)
    assert torch.count_nonzero(kept[3][mask == 0]) == 0
