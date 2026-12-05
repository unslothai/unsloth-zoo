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

"""transformers 5.26 Qwen4 QSA: blocked indexer scoring selects like stock; sparse attend matches the dense mask."""
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402

modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
if not hasattr(modeling, "select_compression_indices"):
    pytest.skip(reason = "transformers < 5.26: the QSA indexer returns a selection mask, covered by "
                "test_qwen4_exp_fast_qsa.py", allow_module_level = True)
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


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    zoo.patch_qwen4_exp()
    assert modeling.Qwen4ExpTextQSAIndexer.forward is zoo.qwen4_topk_indexer_forward
    assert modeling.Qwen4ExpTextAttention.forward is zoo.qwen4_topk_attention_forward
    return zoo


def _indexer_inputs(config, seq, batch = 2, packed = False):
    torch.manual_seed(0)
    indexer = modeling.Qwen4ExpTextQSAIndexer(config, layer_idx = 1).eval()
    hidden = torch.randn(batch, seq, config.hidden_size)
    rotary = modeling.Qwen4ExpTextRotaryEmbedding(config)
    position_ids = torch.arange(seq).view(1, 1, -1).expand(3, batch, -1)
    position_embeddings = rotary(hidden, position_ids)
    kwargs = {}
    if packed:
        cut = seq // 3
        kwargs["cu_seq_lens_q"] = torch.tensor([0, cut, seq], dtype = torch.int32)
        hidden = hidden[:1]
        position_embeddings = tuple(x[:1] for x in position_embeddings)
    mask = create_compression_mask(config = config, inputs_embeds = hidden, attention_mask = None, cache = None, **kwargs)
    return indexer, hidden, position_embeddings, mask


@pytest.mark.parametrize("packed", [False, True])
def test_chunked_indexer_selects_like_stock(patched, monkeypatch, packed):
    config = _config()
    indexer, hidden, pe, mask = _indexer_inputs(config, seq = 203, packed = packed)
    stock = zoo._topk_reference(indexer, "indexer")
    with torch.no_grad():
        want = stock(indexer, hidden, pe, mask)
        before = dict(zoo.QWEN4_QSA_TOPK_STATS)
        same = indexer(hidden, pe, mask)
        assert zoo.QWEN4_QSA_TOPK_STATS["chunked"] == before["chunked"]
        torch.testing.assert_close(same, want, rtol = 0, atol = 0)
        # 64-row blocks, last one ragged.
        monkeypatch.setattr(zoo, "_TOPK_SCORE_BYTES", 1)
        got = indexer(hidden, pe, mask)
    assert zoo.QWEN4_QSA_TOPK_STATS["chunked"] == before["chunked"] + 1
    assert got.shape == want.shape and got.dtype == want.dtype
    # top-k order may differ between equal scores
    torch.testing.assert_close(got.sort(-1).values, want.sort(-1).values, rtol = 0, atol = 0)


def test_chunked_rows_bound_the_score_tensor(patched):
    # 32K tokens, 4 heads x 8192 groups: 2048-row blocks (256 MiB) instead of 4 GiB; 2K stays stock.
    assert zoo._qsa_topk_rows(1, 32768, 4, 8192) == 2048
    assert zoo._qsa_topk_rows(1, 2048, 4, 512) == 0


def test_sparse_attention_matches_dense_mask(patched, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    config = _config()
    torch.manual_seed(0)
    model = modeling.Qwen4ExpForCausalLM(config).float().train()
    input_ids = torch.randint(2, 128, (2, 61))

    def run(sparse):
        monkeypatch.setenv("UNSLOTH_QWEN4_QSA_TOPK_SPARSE", "1" if sparse else "0")
        model.zero_grad(set_to_none = True)
        out = model(input_ids = input_ids, labels = input_ids, use_cache = False)
        out.loss.backward()
        return out.loss.detach(), out.logits.detach(), model.model.layers[1].self_attn.q_proj.weight.grad.clone()

    before = dict(zoo.QWEN4_QSA_TOPK_STATS)
    dense_loss, dense_logits, dense_grad = run(False)
    assert zoo.QWEN4_QSA_TOPK_STATS["sparse"] == before["sparse"]
    sparse_loss, sparse_logits, sparse_grad = run(True)
    assert zoo.QWEN4_QSA_TOPK_STATS["sparse"] == before["sparse"] + 1
    torch.testing.assert_close(sparse_logits, dense_logits, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(sparse_grad, dense_grad, rtol = 1e-4, atol = 1e-6)


def test_kill_switches_keep_stock(patched, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_CHUNKED", "0")
    assert zoo._qsa_topk_rows(1, 32768, 4, 8192) == 0
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_TOPK_SPARSE", "0")
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    config = _config()
    model = modeling.Qwen4ExpForCausalLM(config).float().eval()
    before = dict(zoo.QWEN4_QSA_TOPK_STATS)
    with torch.no_grad():
        model(input_ids = torch.randint(2, 128, (1, 61)), use_cache = False)
    assert zoo.QWEN4_QSA_TOPK_STATS["sparse"] == before["sparse"]
    assert zoo.QWEN4_QSA_TOPK_STATS["reference"] == before["reference"] + 1


def test_config_output_attentions_keeps_eager_weights(patched, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    config = _config()
    config._attn_implementation = "eager"
    config.output_attentions = True
    model = modeling.Qwen4ExpForCausalLM(config).float().eval()
    with torch.no_grad():
        out = model(input_ids = torch.randint(2, 128, (1, 61)), use_cache = False)
    assert [tuple(a.shape) for a in out.attentions] == [(1, 4, 61, 61)]


def test_no_kernel_card_takes_torch_path_only_when_dense_scores_cannot_fit(patched, monkeypatch):
    # T4: no sparse kernel. 8K on Qwen4-35B-A3B (16 heads): 4 GiB of dense scores fit a 14 GiB card, stock stays
    # (faster); 16K needs 16 GiB, which cannot fit, so the chunked torch path runs instead of running out of memory.
    import types as _types
    from unsloth_zoo import sparse_attention

    monkeypatch.setattr(sparse_attention, "sparse_gqa_fast_path", lambda *a, **k: False)
    monkeypatch.setattr(zoo, "_free_device_bytes", lambda device: 14 << 30)
    config = _types.SimpleNamespace(num_attention_heads = 16, num_key_value_heads = 2, _attn_implementation = "sdpa")
    module = _types.SimpleNamespace(config = config, head_dim = 256, training = True, attention_dropout = 0.0)
    hidden = torch.empty(())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert zoo._qsa_topk_sparse_ok(module, hidden, (1, 8192), {}) is None
    assert zoo._qsa_topk_sparse_ok(module, hidden, (1, 16384), {}) == "torch"
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_TOPK_SPARSE", "0")
    assert zoo._qsa_topk_sparse_ok(module, hidden, (1, 16384), {}) is None
