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

"""GRPO's gradient PrefixGrouper stays on when entropy is needed (top_entropy_quantile < 1 or an entropy bonus):
its grad forward scores each target's entropy from the same head row as its log-prob, scattered into the packed
[rows, W] layout, so the entropy mask / bonus see the values a per-row forward gives."""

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


VOCAB, HIDDEN = 23, 6
L = W = 4
ROWS = [[3, 5, 7, 9], [3, 5, 11, 13]]   # both rows share the [3, 5] prefix
FLAT = [3, 5, 7, 9, 11, 13]
POS = [0, 1, 2, 3, 2, 3]
TGT_ROWS = [0, 0, 0, 1, 1, 1]
TGT_COLS = [1, 2, 3, 1, 2, 3]
TGT_PRED = [0, 1, 2, 0, 1, 4]
TGT_FLAT = [1, 2, 3, 1, 4, 5]
TEMPERATURE = 0.7


class _Model(torch.nn.Module):
    """Position-local, so grouped and per-row forwards agree exactly. hidden_states=True is the Unsloth forward."""
    def __init__(self, hidden_states):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB, bias = False)
        self.hidden_states = hidden_states

    def forward(self, input_ids = None, position_ids = None, prefix_seg_info = None, use_cache = None, **kwargs):
        h = torch.tanh(self.emb(input_ids))
        return SimpleNamespace(logits = h if self.hidden_states else self.head(h))


def _source():
    return inspect.getsource(rr.grpo_accumulated_loss)


def _slice(src, start_needle, end_needle):
    start = src.rindex("\n", 0, src.index(start_needle)) + 1
    end = src.rindex("\n", 0, src.index(end_needle, start)) + 1
    return textwrap.dedent(src[start:end])


def _layout():
    pg = pytest.importorskip("unsloth.utils.prefix_grouper")
    t = lambda xs: torch.tensor(xs, dtype = torch.long)  # noqa: E731
    return pg.GroupLayout(
        flat_ids = t(FLAT).unsqueeze(0), position_ids = t(POS).unsqueeze(0), prefix_seg_info = None,
        tgt_rows = t(TGT_ROWS), tgt_cols = t(TGT_COLS), tgt_pred = t(TGT_PRED), tgt_flat = t(TGT_FLAT),
        total_rows = len(ROWS), L = L, W = W, tok_r = 1.0, signature = ("test",),
    )


def _namespace(model, entropy_bonus_on):
    return {
        "os": rr.os, "torch": torch,
        "chunked_hidden_states_selective_log_softmax": rr.chunked_hidden_states_selective_log_softmax,
        "chunked_selective_log_softmax": rr.chunked_selective_log_softmax,
        "_entropy_log_softmax": rr.chunked_hidden_states_selective_log_softmax_recompute,
        "_entropy_bonus_on": entropy_bonus_on, "_support_kwargs": None,
        "_refresh_lm_head": lambda: None, "_fp32_bind": lambda entropy = False: None, "lm_head_bias": None,
        "device_synchronize": lambda *a, **k: None,
        "unwrapped_model": model, "lm_head": model.head.weight, "_pg_layout": _layout(),
        "total_rows": len(ROWS), "multiplier": 1, "autocaster": contextlib.nullcontext(),
        "logit_scale_multiply": 0.0, "logit_scale_divide": 0.0, "logit_softcapping": 0.0,
        "temperature": TEMPERATURE,
    }


def _run(hidden_states, entropy_bonus_on):
    model = _Model(hidden_states)
    ns = _namespace(model, entropy_bonus_on)
    src = _source()
    exec(_slice(src, "def _hidden_logps_and_entropies(", "import math\n"), ns)
    exec(_slice(src, "def _pg_grad_forward(", "if _pg_layout is not None:"), ns)
    return ns["_pg_grad_forward"](entropy = True), model


def _reference():
    """Per-row log-probs and entropies straight from the model, no grouping."""
    model = _Model(hidden_states = False)
    lp = torch.zeros(len(ROWS), L)
    en = torch.zeros(len(ROWS), L)
    for r, row in enumerate(ROWS):
        with torch.no_grad():
            log_p = torch.log_softmax(model(input_ids = torch.tensor([row])).logits.double()[0] / TEMPERATURE, -1)
        for j in range(1, len(row)):
            lp[r, j] = log_p[j - 1, row[j]]
            en[r, j] = -(log_p[j - 1].exp() * log_p[j - 1]).sum()
    return lp[:, -W:], en[:, -W:]


def test_prefix_grouper_engages_when_entropy_is_needed():
    src = _source()
    line = next(x.strip() for x in src.splitlines() if x.strip().startswith("_pg_engage = bool(_pg_funcs)"))
    ns = {"_pg_funcs": (object(),), "trainer": SimpleNamespace(use_vllm = False), "_need_entropy": True}
    exec(line, ns)
    assert ns["_pg_engage"] is True, line


@pytest.mark.parametrize("hidden_states", [True, False], ids = ["hidden_states", "raw_logits"])
@pytest.mark.parametrize("entropy_bonus_on", [False, True], ids = ["mask", "bonus"])
def test_prefix_grouper_forward_scores_entropies(hidden_states, entropy_bonus_on):
    out, _ = _run(hidden_states, entropy_bonus_on)
    assert isinstance(out, tuple) and len(out) == 2 and torch.is_tensor(out[1]), type(out)
    lp, en = out
    ref_lp, ref_en = _reference()
    assert lp.shape == en.shape == (len(ROWS), W)
    assert torch.allclose(lp.float(), ref_lp, atol = 1e-5), (lp, ref_lp)
    assert torch.allclose(en.float(), ref_en, atol = 1e-5), (en, ref_en)
    # log-probs always carry the policy gradient; entropies only for the bonus (the mask needs none)
    assert lp.requires_grad
    if hidden_states:
        assert en.requires_grad is entropy_bonus_on


def test_entropy_bonus_gradient_flows_through_prefix_grouper():
    (lp, en), model = _run(hidden_states = True, entropy_bonus_on = True)
    (en.sum() - lp.sum()).backward()
    ref_model = _Model(hidden_states = False)
    ref = torch.zeros(())
    for row in ROWS:
        log_p = torch.log_softmax(ref_model(input_ids = torch.tensor([row])).logits.float()[0] / TEMPERATURE, -1)
        ent = -(log_p.exp() * log_p).sum(-1)
        sel = log_p[:-1].gather(-1, torch.tensor(row[1:]).unsqueeze(-1)).squeeze(-1)
        ref = ref + ent[: len(row) - 1].sum() - sel.sum()
    ref.backward()
    assert torch.allclose(en.sum() - lp.sum(), ref, atol = 1e-5)
    for a, b in ((model.emb.weight, ref_model.emb.weight), (model.head.weight, ref_model.head.weight)):
        assert torch.allclose(a.grad, b.grad, atol = 1e-5), (a.grad - b.grad).abs().max()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
