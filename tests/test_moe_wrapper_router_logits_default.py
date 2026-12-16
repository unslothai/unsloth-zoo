# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""The Qwen MoE causal-LM wrapper must not forward an unset output_router_logits: from transformers 5.27 an explicit
None reaches output capture and overrides config.output_router_logits, so the router logits and aux loss vanish."""
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
q = pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe")

from unsloth_zoo.temporary_patches.qwen3_moe import _patch_causal_lm_forward_for_hidden_states  # noqa: E402


class _WrappedQwen3Moe(q.Qwen3MoeForCausalLM):
    pass


_patch_causal_lm_forward_for_hidden_states(
    _WrappedQwen3Moe, q.MoeCausalLMOutputWithPast, "test",
    extra_output_kwargs_fn = lambda outputs: {"aux_loss": None, "router_logits": outputs.router_logits},
)


def _model(output_router_logits):
    torch.manual_seed(0)
    cfg = q.Qwen3MoeConfig(hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
                           vocab_size = 64, max_position_embeddings = 64, intermediate_size = 64,
                           moe_intermediate_size = 16, head_dim = 8, num_experts = 4, num_experts_per_tok = 2,
                           decoder_sparse_step = 1, mlp_only_layers = [], router_aux_loss_coef = 0.5,
                           output_router_logits = output_router_logits)
    cfg._attn_implementation = "eager"
    return _WrappedQwen3Moe(cfg).eval()


IDS = torch.arange(12).reshape(2, 6) % 64


def test_wrapper_is_installed():
    assert getattr(_WrappedQwen3Moe.forward, "_unsloth_hidden_states_wrapper", False)


def test_config_output_router_logits_keeps_the_aux_loss():
    model = _model(True)
    with torch.no_grad():
        out = model(input_ids = IDS, labels = IDS)
        ref = _WrappedQwen3Moe.forward.__wrapped__(model, input_ids = IDS, labels = IDS)
    assert out.router_logits is not None and len(out.router_logits) == 2
    assert out.aux_loss is not None
    assert torch.equal(out.loss, ref.loss)


def test_an_explicit_false_still_turns_them_off():
    with torch.no_grad():
        out = _model(True)(input_ids = IDS, labels = IDS, output_router_logits = False)
    assert out.aux_loss is None


def test_hidden_states_path_keeps_router_logits(monkeypatch):
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "1")
    with torch.no_grad():
        out = _model(True)(input_ids = IDS)
    assert out.router_logits is not None and len(out.router_logits) == 2
    assert out.logits.shape[-1] == 32  # hidden states, not vocab logits
