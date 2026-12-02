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

"""transformers 5.25 passes the decoder layer's kwargs (output_router_logits, ...) on to Qwen4Exp's PLE layer and
QSA indexer. Unsloth's replacements of those forwards must take and pass them on, and still work when none come."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402


def test_ple_forward_passes_decoder_kwargs(monkeypatch):
    seen = []

    def reference(self, hidden_states, input_ids, past_key_values, conv_mask = None, **kwargs):
        seen.append(kwargs)
        return hidden_states * 2

    monkeypatch.setattr(zoo, "_reference_ple_forward", reference)
    hidden_states = torch.ones(1, 3, 4)
    out = zoo.qwen4_exp_ple_layer_forward(None, hidden_states, None, None, output_router_logits = True)
    assert torch.equal(out, hidden_states * 2)
    out = zoo.qwen4_exp_ple_layer_forward(None, hidden_states, None, None, conv_mask = None)
    assert seen == [{"output_router_logits": True}, {}]


def test_indexer_forwards_pass_decoder_kwargs(monkeypatch):
    seen = []

    def reference(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, **kwargs):
        seen.append(kwargs)
        return "selected"

    monkeypatch.setattr(zoo, "_reference_qsa_forward", reference)
    hidden_states = torch.ones(1, 3, 4)
    # No mask and a cache: the fast indexer hands over to the guarded reference.
    out = zoo.qwen4_exp_qsa_indexer_forward(None, hidden_states, None, None, object(), output_router_logits = False)
    assert out == "selected"
    assert zoo.qwen4_exp_qsa_indexer_forward_guarded(None, hidden_states, None, None) == "selected"
    assert seen == [{"output_router_logits": False}, {}]


def test_tiny_model_forward_with_output_router_logits(monkeypatch):
    modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    zoo.patch_qwen4_exp()
    assert modeling.Qwen4ExpTextPLELayer.forward is zoo.qwen4_exp_ple_layer_forward
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update"):
        original = getattr(getattr(modeling, name, None), "__wrapped__", None)
        if original is not None:
            monkeypatch.setattr(modeling, name, original)
    config = Qwen4ExpTextConfig(
        hidden_size = 64, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        indexer_budget = 16, indexer_compress_ratio = 4, indexer_head_dim = 16, indexer_n_heads = 2,
        indexer_kv_heads = 1, partial_rotary_factor = 0.25, num_hidden_layers = 2, vocab_size = 128,
        linear_num_key_heads = 2, linear_num_value_heads = 2, linear_key_head_dim = 16, linear_value_head_dim = 16,
        num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 16, shared_expert_intermediate_size = 32,
        hc_count = 2, hc_lowrank = 8, ple_layer_ids = [1], ple_embed_dim = 64, ngram_vocab_size_base = 100,
        layer_types = ["linear_attention", "full_attention"], eos_token_id = 1, router_aux_loss_coef = 0.01,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = modeling.Qwen4ExpForCausalLM(config).eval()
    input_ids = torch.randint(2, 128, (2, 24))
    with torch.no_grad():
        plain = model(input_ids = input_ids, labels = input_ids, output_router_logits = False)
        routed = model(input_ids = input_ids, labels = input_ids, output_router_logits = True)
    assert torch.equal(plain.logits, routed.logits)
    assert torch.isfinite(routed.loss) and routed.aux_loss is not None
