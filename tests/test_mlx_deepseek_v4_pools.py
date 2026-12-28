# SPDX-License-Identifier: AGPL-3.0-only
import pytest

mx = pytest.importorskip("mlx.core")

from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("needs real MLX, the torch shim is installed", allow_module_level = True)

language = pytest.importorskip("mlx_vlm.models.deepseek_v4.language")

from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.deepseek_v4.config import ModelConfig

from unsloth_zoo.mlx import loader, utils

LENGTH = 301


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


@pytest.mark.parametrize("index_topk", [512, 20])
def test_a_training_row_reads_no_later_token(index_topk):
    model = _model(index_topk)
    row = mx.random.randint(3, 97, (2, LENGTH))
    utils.acquire_mlx_training_patches()
    try:
        logits = model(row).logits
        for cut in (1, 3, 4, 127, 128, 150, LENGTH - 1):
            other = mx.concatenate([row[:, :cut], mx.random.randint(3, 97, (2, LENGTH - cut))], axis = 1)
            changed = model(other).logits
            assert mx.array_equal(logits[:, :cut], changed[:, :cut]), cut
            assert not mx.array_equal(logits[:, cut:], changed[:, cut:])
    finally:
        utils.release_mlx_training_patches()
    cached = model(row, cache = model.make_cache()).logits
    assert mx.allclose(logits, cached, atol = 1e-4), mx.abs(logits - cached).max()


def test_a_compiled_checkpointed_step_trains_the_same():
    model = _model(20)
    row = mx.random.randint(3, 97, (2, 40))

    def step(compiled):
        def loss(params):
            model.update(params)
            logits = model(row[:, :-1]).logits
            return (mx.logsumexp(logits, axis = -1) - mx.take_along_axis(logits, row[:, 1:, None], axis = -1)[..., 0]).mean()

        params = model.trainable_parameters()
        out = (mx.compile if compiled else lambda f: f)(mx.value_and_grad(loss))(params)
        mx.eval(out)
        model.update(params)
        return dict(tree_flatten(out))

    utils.acquire_mlx_training_patches()
    try:
        plain = step(False)
        utils.apply_gradient_checkpointing(model)
        checkpointed = step(True)
    finally:
        utils.remove_gradient_checkpointing(model)
        utils.release_mlx_training_patches()
    assert mx.abs(plain["1.model.layers.1.attn.compressor.wkv.weight"]).max() > 0
    for name, value in plain.items():
        assert mx.allclose(value, checkpointed[name], rtol = 1e-2, atol = 1e-5), name


def test_a_padded_row_scores_as_it_does_alone():
    model = _model(512)
    row = mx.random.randint(3, 97, (1, 150))
    padded = mx.concatenate([row, mx.zeros((1, LENGTH - 150), dtype = row.dtype)], axis = 1)
    alone, beside = model(row).logits, model(padded).logits[:, :150]
    assert mx.allclose(alone, beside, atol = 1e-4), mx.abs(alone - beside).max()


def test_an_mlx_vlm_that_hides_later_pools_itself_is_left_alone(monkeypatch):
    _model(512)
    repaired = language.SparseCompressedAttention.__call__, getattr(language.SparseCompressedAttention, "_attend", None)
    monkeypatch.setattr(language, "_unsloth_causal_pools", False)
    loader._ensure_deepseek_v4_causal_pools("deepseek_v4")
    assert repaired == (language.SparseCompressedAttention.__call__, getattr(language.SparseCompressedAttention, "_attend", None))
