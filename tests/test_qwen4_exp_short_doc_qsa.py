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

import pytest

def _qsa_selects_topk():
    try:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling
    except Exception:
        return False
    return hasattr(modeling, "select_compression_indices")


# These paths re-implement the selection-mask QSA of transformers 5.22 - 5.25; on the top-k one (5.26+) Unsloth leaves
# the indexer and attention stock (test_qwen4_exp_transformers_5_26.py).
pytestmark = pytest.mark.skipif(_qsa_selects_topk(), reason = "transformers' QSA selects top-k blocks; left stock")
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

from unsloth_zoo import sparse_attention as sa  # noqa: E402
from unsloth_zoo.temporary_patches import qwen4_exp as zoo_qwen4_exp  # noqa: E402

BUDGET, RATIO = 16, 4

PACKS = {
    "all_under_budget": ([11, 13, 15], True),
    "all_at_budget": ([16, 16, 16], True),
    "all_just_under_budget_plus_ratio": ([19, 19, 19], True),
    "all_at_budget_plus_ratio": ([20, 20, 20], False),
    "mixed_one_long": ([10, 31, 12], False),
}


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


def _packed(lengths, b = 2):
    doc = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])
    s = doc.numel()
    causal = torch.tril(torch.ones(s, s, dtype = torch.bool))
    return (causal & (doc[:, None] == doc[None, :])).expand(b, s, s).clone().unsqueeze(1)


def _inputs(b, s, rotary, seed = 1):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(b, s, 64, generator = g, dtype = torch.float64)
    pos = torch.arange(s).unsqueeze(0).expand(3, b, -1)
    cos, sin = rotary(hidden.float(), pos)
    return hidden, (cos.double(), sin.double())


def _selection_mask(selected, s):
    out = torch.zeros(*selected.shape[:2], s + 1, dtype = torch.bool)
    out.scatter_(-1, torch.where(selected >= 0, selected, s).long(), True)
    return out[..., :s]


def _counted(indexer):
    calls = []
    indexer.index_qk_proj.register_forward_hook(lambda *_: calls.append(1))
    return calls


@pytest.mark.parametrize("exact", ["1", "0"], ids = ["exact_ties", "default_ties"])
@pytest.mark.parametrize("pack", list(PACKS))
def test_short_document_pack_skips_the_indexer_with_the_same_selection(monkeypatch, pack, exact):
    monkeypatch.setenv("UNSLOTH_QWEN4_EXP_EXACT_TIES", exact)
    lengths, short = PACKS[pack]
    config, attention, rotary = _module()
    mask = _packed(lengths)
    b, s = mask.shape[0], mask.shape[-1]
    assert s >= BUDGET + RATIO   # row-width gates (row < budget + ratio) must not fire
    hidden, pe = _inputs(b, s, rotary)
    calls = _counted(attention.indexer)
    stats = getattr(sa, "QSA_SHORT_DOC_STATS", None)
    before = dict(stats or {})
    with torch.no_grad():
        ours = sa.qsa_select_tokens(attention.indexer, hidden, pe, mask, modeling.apply_rotary_pos_emb)
    assert ours is not None
    assert len(calls) == (0 if short else 1)
    assert stats is not None or not short
    if stats is not None:
        assert stats["short"] - before["short"] == int(short)
        assert stats["scored"] - before["scored"] == int(not short)

    monkeypatch.setenv("UNSLOTH_QWEN4_EXP_SHORT_DOC_QSA", "0")
    with torch.no_grad():
        scored = sa.qsa_select_tokens(attention.indexer, hidden, pe, mask, modeling.apply_rotary_pos_emb)
        assert len(calls) == (1 if short else 2)
        reference = getattr(zoo_qwen4_exp, "_reference_qsa_forward", None) or modeling.Qwen4ExpTextQSAIndexer.forward
        ref = reference(attention.indexer, hidden, pe, mask, None)
    ref = (ref if ref.dtype == torch.bool else ref == 0)[:, 0] & mask[:, 0]
    ours_mask = _selection_mask(ours, s)
    assert ours.shape == scored.shape and ours.dtype == scored.dtype
    torch.testing.assert_close((ours >= 0).sum(-1), (scored >= 0).sum(-1), rtol = 0, atol = 0)
    torch.testing.assert_close(ours[..., -(RATIO - 1):], scored[..., -(RATIO - 1):], rtol = 0, atol = 0)
    torch.testing.assert_close(ours_mask, _selection_mask(scored, s), rtol = 0, atol = 0)
    if short:
        torch.testing.assert_close(ours_mask, mask[:, 0], rtol = 0, atol = 0)
        torch.testing.assert_close(ours_mask, ref, rtol = 0, atol = 0)


def test_short_document_pack_attention_matches_reference_forward_and_backward(monkeypatch):
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    monkeypatch.setenv("UNSLOTH_QWEN4_EXP_EXACT_TIES", "1")
    config, attention, rotary = _module("sdpa")
    mask = _packed([19, 16, 19])
    b, s = mask.shape[0], mask.shape[-1]
    hidden, pe = _inputs(b, s, rotary)
    calls = _counted(attention.indexer)
    params = [p for p in attention.parameters() if p.requires_grad]
    go = torch.randn(b, s, 64, dtype = torch.float64)

    def run(fn):
        x = hidden.clone().requires_grad_()
        out = fn(x)
        grads = torch.autograd.grad(out, [x] + params, go, allow_unused = True)
        return out.detach(), grads

    ours_out, ours_g = run(lambda x: zoo_qwen4_exp._qwen4_exp_sparse_attention(attention, x, pe, mask, None, {})[0])
    assert len(calls) == 0
    forward = modeling.Qwen4ExpTextAttention.forward
    if forward is getattr(zoo_qwen4_exp, "qwen4_exp_attention_forward", None):
        forward = zoo_qwen4_exp._reference_attention_forward
    ref_out, ref_g = run(lambda x: forward(attention, x, pe, mask, None)[0])
    torch.testing.assert_close(ours_out, ref_out, rtol = 1e-10, atol = 1e-10)
    for x, y in zip(ours_g, ref_g):
        if x is None and y is None:
            continue
        x = torch.zeros_like(y) if x is None else x
        y = torch.zeros_like(x) if y is None else y
        torch.testing.assert_close(x, y, rtol = 1e-9, atol = 1e-10)


def test_cache_prefill_keeps_the_indexer(monkeypatch):
    # Cache needs the indexer keys: no shortcut with past_key_values.
    from transformers import DynamicCache
    config, attention, rotary = _module("sdpa")
    mask = _packed([11, 13, 15], b = 1)
    hidden, pe = _inputs(1, mask.shape[-1], rotary)
    calls = _counted(attention.indexer)
    cache = DynamicCache(config = config)
    with torch.no_grad():
        out = sa.qsa_select_tokens(attention.indexer, hidden, pe, mask, modeling.apply_rotary_pos_emb,
                                   past_key_values = cache)
    assert out is not None and len(calls) == 1
    assert cache.layers[3].indexer_keys is not None


@pytest.mark.parametrize("floaty", [False, True], ids = ["bool_mask", "float_mask"])
def test_indexer_mask_of_a_short_document_pack_is_the_visible_mask(floaty):
    config, attention, rotary = _module()
    mask = _packed([19, 16, 19])
    b, s = mask.shape[0], mask.shape[-1]
    hidden, pe = _inputs(b, s, rotary)
    calls = _counted(attention.indexer)
    m = torch.zeros(mask.shape, dtype = torch.float64).masked_fill(~mask, torch.finfo(torch.float64).min) if floaty else mask
    out = zoo_qwen4_exp._qwen4_exp_vectorised_indexer_mask(attention.indexer, hidden, pe, m)
    assert out is not None and len(calls) == 0
    out = out if out.dtype == torch.bool else out == 0
    torch.testing.assert_close(out, mask, rtol = 0, atol = 0)
