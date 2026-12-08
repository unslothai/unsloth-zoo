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

"""Qwen4 chunked QSA top-k selection returns integer indices: it must build no autograd graph while training."""
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402

BUDGET, GROUP, HEAD_DIM, ROWS = 16, 4, 8, 64


def _select_topk_indices(scores, budget):
    k = min(budget, scores.shape[-1])
    top_scores, indices = scores.topk(k, dim = -1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


class _Saved:
    """Counts tensors autograd saves for backward (what activation offload would copy)."""

    def __init__(self):
        self.count = 0
        self.hooks = torch.autograd.graph.saved_tensors_hooks(self._pack, lambda t: t)

    def _pack(self, tensor):
        self.count += 1
        return tensor

    def __enter__(self):
        self.hooks.__enter__()
        return self

    def __exit__(self, *exc):
        return self.hooks.__exit__(*exc)


def test_select_rows_saves_nothing_for_backward():
    seq = 200
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(1, seq, 2, HEAD_DIM, generator = generator, requires_grad = True)
    k = torch.randn(1, seq // GROUP, HEAD_DIM, generator = generator, requires_grad = True)
    counts = torch.arange(seq + 1)[None]
    with _Saved() as saved:
        got = zoo._qsa_topk_select_rows(q, k, counts, BUDGET, GROUP, HEAD_DIM, ROWS, _select_topk_indices)
    assert saved.count == 0
    assert got.dtype == torch.int32 and got.grad_fn is None
    with torch.no_grad():
        want = zoo._qsa_topk_select_rows(q, k, counts, BUDGET, GROUP, HEAD_DIM, ROWS, _select_topk_indices)
    assert torch.equal(got, want)


modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
if not hasattr(modeling, "select_compression_indices"):
    pytest.skip(reason = "transformers < 5.26: no top-k QSA indexer", allow_module_level = True)
from transformers.masking_utils import create_compression_mask  # noqa: E402


def _config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    config = Qwen4ExpTextConfig(
        hidden_size = 64, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        indexer_budget = 16, indexer_compress_ratio = 4, indexer_head_dim = 16, indexer_n_heads = 2,
        indexer_kv_heads = 1, partial_rotary_factor = 0.25, num_hidden_layers = 2, vocab_size = 128,
        linear_num_key_heads = 2, linear_num_value_heads = 2, linear_key_head_dim = 16, linear_value_head_dim = 16,
        num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 16, shared_expert_intermediate_size = 32,
        hc_count = 2, hc_lowrank = 8, ple_layer_ids = [1], ple_embed_dim = 64, ngram_vocab_size_base = 100,
        layer_types = ["linear_attention", "full_attention"], eos_token_id = 1,
    )
    config._attn_implementation = "sdpa"
    return config


def test_chunked_indexer_saves_nothing_and_keeps_gradients(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    zoo.patch_qwen4_exp()
    assert modeling.Qwen4ExpTextQSAIndexer.forward is zoo.qwen4_topk_indexer_forward
    config = _config()
    torch.manual_seed(0)
    model = modeling.Qwen4ExpForCausalLM(config).float().train()
    indexer = model.model.layers[1].self_attn.indexer
    seq = 203
    hidden = torch.randn(1, seq, config.hidden_size, requires_grad = True)
    rotary = modeling.Qwen4ExpTextRotaryEmbedding(config)
    position_embeddings = rotary(hidden, torch.arange(seq).view(1, 1, -1).expand(3, 1, -1))
    mask = create_compression_mask(config = config, inputs_embeds = hidden, attention_mask = None, cache = None)
    with torch.no_grad():
        want = zoo._topk_reference(indexer, "indexer")(indexer, hidden, position_embeddings, mask)

    input_ids = torch.randint(2, 128, (1, seq))

    def step():
        model.zero_grad(set_to_none = True)
        model(input_ids = input_ids, labels = input_ids, use_cache = False).loss.backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    stock_grads = step()
    # 64-row scoring blocks: the chunked path.
    monkeypatch.setattr(zoo, "_TOPK_SCORE_BYTES", 1)
    before = zoo.QWEN4_QSA_TOPK_STATS["chunked"]
    with _Saved() as saved:
        got = indexer(hidden, position_embeddings, mask)
    assert zoo.QWEN4_QSA_TOPK_STATS["chunked"] == before + 1
    assert saved.count == 0
    assert got.grad_fn is None
    torch.testing.assert_close(got.sort(-1).values, want.sort(-1).values, rtol = 0, atol = 0)

    chunked_grads = step()
    assert zoo.QWEN4_QSA_TOPK_STATS["chunked"] == before + 2
    assert chunked_grads.keys() == stock_grads.keys()
    assert not any(name.startswith("model.layers.1.self_attn.indexer.") for name in chunked_grads)
    for name in stock_grads:
        torch.testing.assert_close(chunked_grads[name], stock_grads[name], rtol = 1e-5, atol = 1e-6)
