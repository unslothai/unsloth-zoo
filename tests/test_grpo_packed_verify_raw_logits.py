# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import inspect
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

import unsloth_zoo.rl_replacements as rr


VOCAB, HIDDEN = 17, 8
PAD_ID, L, KEEP = 0, 8, 4


class _Model(torch.nn.Module):
    """hidden_states=False ignores UNSLOTH_RETURN_HIDDEN_STATES; position-local, so packed matches per-row."""
    def __init__(self, hidden_states = False):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB, bias = False)
        self.hidden_states = hidden_states

    def forward(self, input_ids = None, position_ids = None,
                packed_seq_lengths = None, use_cache = None, **kwargs):
        h = torch.tanh(self.emb(input_ids))
        return SimpleNamespace(logits = h if self.hidden_states else self.head(h))


def _line_at(src, needle):
    return src.rindex("\n", 0, src.index(needle)) + 1


def _packed_block_source():
    src = inspect.getsource(rr.grpo_accumulated_loss)
    start = _line_at(src, "    new_logprobs = None")
    end = _line_at(src, "    # ---- PrefixGrouper resolution")
    return textwrap.dedent(src[start:end])


def _run_packed_block(hidden_states = False, need_entropy = False):
    model = _Model(hidden_states = hidden_states)
    lm_head = model.head.weight                       # [vocab, hidden]
    input_ids = torch.tensor([
        [PAD_ID, PAD_ID, 3, 5, 7, 9, 11, 13],
        [PAD_ID, 2,      4, 6, 8, 10, 12, 14],
    ])
    left_pad = rr.calculate_pad_tokens_in_prompt(input_ids, KEEP, PAD_ID)
    max_left_pad = int(left_pad.max())
    completion_mask = rr.create_completion_attention_mask(
        input_ids[:, -(KEEP + max_left_pad):], left_pad, max_left_pad, PAD_ID,
    )
    ns = {
        "os": rr.os, "torch": torch,
        "chunked_hidden_states_selective_log_softmax":
            rr.chunked_hidden_states_selective_log_softmax,
        "chunked_selective_log_softmax": rr.chunked_selective_log_softmax,
        "_refresh_lm_head": lambda: None, "_fp32_bind": lambda entropy = False: None, "lm_head_bias": None,
        "_fused_route": False, "_fused_pack": None, "_pg_layout": None, "_sc_ids": None, "_sampling_support": None,
        "create_completion_attention_mask": rr.create_completion_attention_mask,
        "device_synchronize": lambda *a, **k: None,
        # The block swallows exceptions, so logging is on to record why packing was rejected.
        "UNSLOTH_ENABLE_LOGGING": True,
        "trainer": SimpleNamespace(processing_class = SimpleNamespace(pad_token_id = PAD_ID)),
        "unwrapped_model": model,
        "lm_head": lm_head,
        "input_ids": input_ids,
        "left_pad_tokens_per_prompt": left_pad,
        "max_left_pad": max_left_pad,
        "completion_mask": completion_mask,
        "logits_to_keep": KEEP,
        "total_rows": input_ids.shape[0],
        "batch_size": input_ids.shape[0],
        "_collective_forwards": False,
        "multiplier": 1,
        "autocaster": contextlib.nullcontext(),
        "pixel_values": None, "token_type_ids": None, "mm_token_type_ids": None,
        "_pg_skip_pack": False,
        "pad_eos_rows": None,   # pad != eos here
        "prompt_real_mask": None,   # no pad-id prompt tokens here
        "logit_scale_multiply": 0.0, "logit_scale_divide": 0.0,
        "logit_softcapping": 0.0, "temperature": 1.0,
        "_need_entropy": need_entropy,
        "_hidden_logps_and_entropies": lambda h, ids, chunks: rr.chunked_hidden_states_selective_log_softmax_recompute(
            h, lm_head, ids, chunks, return_entropy = True,
        ),
        "_raw_logits_entropies": lambda logits: -(
            torch.log_softmax(logits.float(), -1).exp() * torch.log_softmax(logits.float(), -1)
        ).sum(-1),
    }
    exec(_packed_block_source(), ns)
    return ns, model, input_ids, max_left_pad


def _rejected(ns, capsys):
    reason = capsys.readouterr().out.strip() or "no log line"
    return f"packed path rejected; nothing to compare (verify diff={ns.get('_pack_diff')}): {reason}"


def _reference_logprobs(model, input_ids, max_left_pad):
    """Pads are dropped first, so each row's leading token stays 0, as in the packed scatter."""
    width = KEEP + max_left_pad
    out = torch.zeros(input_ids.shape[0], L)
    for row in range(input_ids.shape[0]):
        cols = (input_ids[row] != PAD_ID).nonzero(as_tuple = False).squeeze(1)
        real = input_ids[row][cols].unsqueeze(0)
        with torch.no_grad():
            out_ = model(input_ids = real).logits.float()
            if model.hidden_states: out_ = out_ @ model.head.weight.t().float()
            logps = torch.log_softmax(out_, dim = -1)[0]
        for j in range(1, real.shape[1]):
            out[row, cols[j]] = logps[j - 1, real[0, j]]
    return out[:, -width:]


def test_verifier_survives_a_forward_that_returns_real_logits():
    ns, model, input_ids, max_left_pad = _run_packed_block()
    assert getattr(model, "_unsloth_seq_packing_grad_ok", None) is not False, (
        "the first-use verifier sent raw logits into the lm_head matmul, so "
        "packing was disabled for the whole run and the packed raw-logits "
        "branch is unreachable"
    )
    assert ns["_pack_use"] is True
    assert ns["_pack_result"] is not None


@pytest.mark.parametrize("hidden_states", [False, True])
def test_verified_packed_result_matches_the_per_row_logprobs(hidden_states, capsys):
    ns, model, input_ids, max_left_pad = _run_packed_block(hidden_states = hidden_states)
    if not ns["_pack_use"]:
        pytest.fail(_rejected(ns, capsys))
    mask = rr.create_completion_attention_mask(
        input_ids[:, -(KEEP + max_left_pad):],
        rr.calculate_pad_tokens_in_prompt(input_ids, KEEP, PAD_ID),
        max_left_pad, PAD_ID,
    ).float()
    ref = _reference_logprobs(model, input_ids, max_left_pad)
    got = ns["_pack_result"].detach().float()
    assert torch.allclose(got * mask, ref * mask, atol = 1e-5), (got * mask, ref * mask)


@pytest.mark.parametrize("hidden_states", [False, True])
def test_packed_entropies_match_the_per_row_entropies(hidden_states, capsys):
    ns, model, input_ids, max_left_pad = _run_packed_block(hidden_states = hidden_states, need_entropy = True)
    if not ns["_pack_use"]:
        pytest.fail(_rejected(ns, capsys))
    width = KEEP + max_left_pad
    mask = rr.create_completion_attention_mask(
        input_ids[:, -width:], rr.calculate_pad_tokens_in_prompt(input_ids, KEEP, PAD_ID), max_left_pad, PAD_ID,
    ).float()
    ref = torch.zeros(input_ids.shape[0], L)
    for row in range(input_ids.shape[0]):
        cols = (input_ids[row] != PAD_ID).nonzero(as_tuple = False).squeeze(1)
        real = input_ids[row][cols].unsqueeze(0)
        with torch.no_grad():
            out_ = model(input_ids = real).logits.float()
            if model.hidden_states: out_ = out_ @ model.head.weight.t().float()
            log_p = torch.log_softmax(out_, dim = -1)[0]
        for j in range(1, real.shape[1]):
            ref[row, cols[j]] = -(log_p[j - 1].exp() * log_p[j - 1]).sum()
    got = ns["_pack_entropies"].detach().float()
    assert torch.allclose(got * mask, ref[:, -width:] * mask, atol = 1e-5), (got * mask, ref[:, -width:] * mask)
    torch.testing.assert_close(ns["_pack_result"].detach().float() * mask, _reference_logprobs(model, input_ids, max_left_pad) * mask, atol = 1e-5, rtol = 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
