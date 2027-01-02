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

"""Left-padded rows see no key: the vectorised QSA indexer mask must take them (not fall back to the per-query loop)
and select exactly what transformers' loop selects."""

import os

import pytest

def _qsa_selects_topk():
    try:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling
    except Exception:
        return False
    return hasattr(modeling, "select_compression_indices")


pytestmark = pytest.mark.skipif(_qsa_selects_topk(), reason = "transformers' QSA selects top-k blocks; left stock")
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

from unsloth_zoo import sparse_attention as sa  # noqa: E402
from unsloth_zoo.temporary_patches import qwen4_exp as zoo_qwen4_exp  # noqa: E402

BUDGET, RATIO = 16, 4


def _module(attn = "eager", seed = 0):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    config = Qwen4ExpTextConfig(
        hidden_size = 64, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        indexer_budget = BUDGET, indexer_compress_ratio = RATIO, indexer_head_dim = 16, indexer_n_heads = 2,
        indexer_kv_heads = 1, partial_rotary_factor = 0.25, num_hidden_layers = 4, vocab_size = 128,
        layer_types = ["linear_attention"] * 3 + ["full_attention"],
    )
    config._attn_implementation = attn
    torch.manual_seed(seed)
    attention = modeling.Qwen4ExpTextAttention(config, layer_idx = 3).double()
    rotary = modeling.Qwen4ExpTextRotaryEmbedding(config)
    return config, attention, rotary


def _left_padded(pads, s, float_mask = False):
    """transformers' causal mask for a left-padded batch: query rows inside the padding see no key."""
    keys = torch.arange(s)[None] >= torch.tensor(pads)[:, None]                       # [b, s]
    causal = torch.tril(torch.ones(s, s, dtype = torch.bool))
    mask = (causal[None] & keys[:, None, :]).unsqueeze(1)                            # [b, 1, s, s]
    if float_mask:
        mask = torch.zeros(mask.shape, dtype = torch.float64).masked_fill(~mask, torch.finfo(torch.float64).min)
    return mask


def _inputs(b, s, rotary, seed = 1):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(b, s, 64, generator = g, dtype = torch.float64)
    pos = torch.arange(s).unsqueeze(0).expand(3, b, -1)
    cos, sin = rotary(hidden.float(), pos)
    return hidden, (cos.double(), sin.double())


def _reference():
    return getattr(zoo_qwen4_exp, "_reference_qsa_forward", None) or modeling.Qwen4ExpTextQSAIndexer.forward


def _as_bool(mask):
    return mask if mask.dtype == torch.bool else mask == 0


# Pads: none, under a block, several blocks, and a row padded past the budget + ratio boundary.
CASES = {
    "short_rows": ([0, 3, 9], 19),          # every row within budget + ratio: short-document path
    "scored_rows": ([0, 5, 13], 61),        # rows longer than the budget: scored top-k path
    "mostly_padding": ([2, 50, 58], 61),    # rows with fewer visible keys than a block
}


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("case", list(CASES))
def test_left_padded_indexer_mask_is_vectorised_and_matches_the_loop(monkeypatch, case, attn):
    monkeypatch.setenv("UNSLOTH_QWEN4_EXP_VECTORISED_QSA", "1")
    pads, s = CASES[case]
    config, attention, rotary = _module(attn)
    mask = _left_padded(pads, s, float_mask = attn == "eager")
    hidden, pe = _inputs(len(pads), s, rotary)
    assert sa._contiguous_rows(_as_bool(mask)[:, 0]) is None        # the sparse attention path still declines
    before = zoo_qwen4_exp.QWEN4_EXP_INDEXER_STATS["vectorised"]
    with torch.no_grad():
        ours = zoo_qwen4_exp._qwen4_exp_vectorised_indexer_mask(attention.indexer, hidden, pe, mask)
        ref = _reference()(attention.indexer, hidden, pe, mask, None)
    assert ours is not None, "left-padded mask fell back to the per-query loop"
    assert zoo_qwen4_exp.QWEN4_EXP_INDEXER_STATS["vectorised"] == before + 1
    torch.testing.assert_close(_as_bool(ours), _as_bool(ref), rtol = 0, atol = 0)
    empty = ~_as_bool(mask)[:, 0].any(-1)
    assert empty.any() and not _as_bool(ours)[:, 0][empty].any()


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_left_padded_attention_matches_reference_forward_and_backward(monkeypatch, attn):
    monkeypatch.setenv("UNSLOTH_QWEN4_EXP_VECTORISED_QSA", "1")
    pads, s = [0, 7, 22], 61
    config, attention, rotary = _module(attn)
    mask = _left_padded(pads, s, float_mask = attn == "eager")
    hidden, pe = _inputs(len(pads), s, rotary)
    valid = ~torch.cat([torch.arange(s)[None] < p for p in pads])                    # [b, s] non-padded queries
    reference = _reference()
    # The indexer's projections get no gradient (its selection is a boolean mask), in both paths.
    params = [p for n, p in attention.named_parameters() if p.requires_grad and not n.startswith("indexer.")]

    def run(indexer_forward):
        monkeypatch.setattr(type(attention.indexer), "forward", indexer_forward)
        x = hidden.clone().requires_grad_(True)
        out, _ = modeling.Qwen4ExpTextAttention.forward(attention, x, pe, mask, None)
        out[valid].square().mean().backward()
        grads = [x.grad] + [p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        return out.detach(), grads

    before = zoo_qwen4_exp.QWEN4_EXP_INDEXER_STATS["vectorised"]
    ours, ours_grads = run(zoo_qwen4_exp.qwen4_exp_qsa_indexer_forward)
    assert zoo_qwen4_exp.QWEN4_EXP_INDEXER_STATS["vectorised"] == before + 1
    ref, ref_grads = run(reference)
    torch.testing.assert_close(ours[valid], ref[valid], rtol = 0, atol = 0)
    for a, b in zip(ours_grads, ref_grads):
        torch.testing.assert_close(a, b, rtol = 0, atol = 0, equal_nan = True)
