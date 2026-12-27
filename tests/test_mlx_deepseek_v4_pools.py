# SPDX-License-Identifier: AGPL-3.0-only
import pytest

mx = pytest.importorskip("mlx.core")
language = pytest.importorskip("mlx_vlm.models.deepseek_v4.language")

from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.deepseek_v4.config import ModelConfig

from unsloth_zoo.mlx import loader, utils

LENGTH, CHANGED = 301, 150


def _model(index_topk):
    loader._ensure_deepseek_v4_causal_pools("deepseek_v4")
    mx.random.seed(0)
    model = language.LanguageModel(ModelConfig(
        vocab_size = 97, hidden_size = 64, moe_intermediate_size = 32, num_hidden_layers = 3, num_attention_heads = 4,
        n_routed_experts = 4, num_experts_per_tok = 2, q_lora_rank = 32, qk_rope_head_dim = 8, head_dim = 32,
        compress_ratios = [0, 4, 128], sliding_window = 8, o_groups = 2, o_lora_rank = 16, index_n_heads = 32,
        index_head_dim = 16, index_topk = index_topk, hc_mult = 2, num_hash_layers = 0, num_nextn_predict_layers = 0,
        max_position_embeddings = 512,
    ))
    weights = [(name, 0.2 * mx.random.normal(value.shape) if value.ndim > 1 and "norm" not in name else value.astype(mx.float32))
               for name, value in tree_flatten(model.parameters()) if mx.issubdtype(value.dtype, mx.floating)]
    model.update(tree_unflatten(weights))
    return model


# 512 keeps every pool in view, 20 lets the indexer choose.
@pytest.mark.parametrize("index_topk", [512, 20])
def test_a_training_row_reads_no_later_token(index_topk):
    model = _model(index_topk)
    row = mx.random.randint(3, 97, (2, LENGTH))
    other = mx.concatenate([row[:, :CHANGED], mx.random.randint(3, 97, (2, LENGTH - CHANGED))], axis = 1)
    utils.acquire_mlx_training_patches()
    try:
        logits, changed = model(row).logits, model(other).logits
    finally:
        utils.release_mlx_training_patches()
    assert mx.array_equal(logits[:, :CHANGED], changed[:, :CHANGED])
    assert not mx.array_equal(logits[:, CHANGED:], changed[:, CHANGED:])
    cached = model(row, cache = model.make_cache()).logits
    assert mx.allclose(logits, cached, atol = 1e-4), mx.abs(logits - cached).max()


def test_a_padded_row_scores_as_it_does_alone():
    model = _model(512)
    row = mx.random.randint(3, 97, (1, CHANGED))
    padded = mx.concatenate([row, mx.zeros((1, LENGTH - CHANGED), dtype = row.dtype)], axis = 1)
    alone, beside = model(row).logits, model(padded).logits[:, :CHANGED]
    assert mx.allclose(alone, beside, atol = 1e-4), mx.abs(alone - beside).max()
