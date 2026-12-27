# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402

modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")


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


def test_topk_indexer_trains_unpatched(monkeypatch):
    if not hasattr(modeling, "select_compression_indices"):
        pytest.skip("this transformers' QSA indexer returns a selection mask (patched path)")
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    zoo.patch_qwen4_exp()
    # Mask-API fast paths must not replace top-k QSA
    assert modeling.Qwen4ExpTextQSAIndexer.forward not in (
        zoo.qwen4_exp_qsa_indexer_forward, zoo.qwen4_exp_qsa_indexer_forward_guarded
    )
    assert modeling.Qwen4ExpTextAttention.forward is not zoo.qwen4_exp_attention_forward
    torch.manual_seed(0)
    model = modeling.Qwen4ExpForCausalLM(_config()).train()
    # Long enough that the indexer selects.
    input_ids = torch.randint(2, 128, (2, 40))
    out = model(input_ids = input_ids, labels = input_ids)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert model.model.layers[1].self_attn.q_proj.weight.grad is not None


def test_ple_forward_without_kernel_funcs_matches(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    zoo.patch_qwen4_exp()
    assert modeling.Qwen4ExpTextPLELayer.forward is zoo.qwen4_exp_ple_layer_forward
    config = _config()
    torch.manual_seed(0)
    layer = modeling.Qwen4ExpTextPLELayer(config, layer_idx = 1, ple_layer_index = 0).eval()
    if "_kernel_funcs" not in layer.__dict__:
        pytest.skip("this transformers / kernels does not wrap the PLE layer in use_kernelized_func")
    hidden_states = torch.randn(2, 12, config.hc_count * config.hidden_size)
    input_ids = torch.randint(2, 128, (2, 12))
    with torch.no_grad():
        want = layer(hidden_states, input_ids, None)
        # Unsloth's compiled copy of the class never sets _kernel_funcs.
        del layer.__dict__["_kernel_funcs"]
        got = layer(hidden_states, input_ids, None)
    torch.testing.assert_close(got, want, rtol = 0, atol = 0)


def test_reference_is_untouched_without_kernels_wrapper():
    def forward(self, hidden_states):
        return hidden_states

    assert zoo._without_unset_kernel_funcs(forward) is forward
