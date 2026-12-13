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

"""CPU chunked cross entropy covers the stock Qwen2 MoE, Qwen3 MoE, OLMoE and Mixtral heads while their router
aux loss is off: the SFT loss and gradients match the stock forward (float64 oracle) without [B, S, V] logits.
Router logits asked for in the config or the call keep the stock forward, aux loss included."""

import pytest
import torch
import transformers


def _build(name, aux = False):
    T = transformers
    kw = dict(hidden_size = 64, intermediate_size = 96, num_hidden_layers = 2, num_attention_heads = 4,
              num_key_value_heads = 2, head_dim = 16, vocab_size = 512, num_experts_per_tok = 2,
              output_router_logits = aux, router_aux_loss_coef = 0.05, tie_word_embeddings = False)
    if name == "mixtral":
        model = T.MixtralForCausalLM(T.MixtralConfig(**kw, num_local_experts = 4))
    elif name == "olmoe":
        model = T.OlmoeForCausalLM(T.OlmoeConfig(**kw, num_experts = 4))
    elif name == "qwen2_moe":
        model = T.Qwen2MoeForCausalLM(T.Qwen2MoeConfig(**kw, num_experts = 4, moe_intermediate_size = 48,
                                                       shared_expert_intermediate_size = 64))
    else:
        model = T.Qwen3MoeForCausalLM(T.Qwen3MoeConfig(**kw, num_experts = 4, moe_intermediate_size = 48,
                                                       decoder_sparse_step = 1))
    # The float64 oracle needs eager experts: grouped_mm rejects float64 on CPU (torch 2.15).
    if hasattr(model, "set_experts_implementation"):
        model.set_experts_implementation("eager")
    return model


def _batch():
    ids = torch.randint(0, 512, (2, 40), generator = torch.Generator().manual_seed(1))
    labels = ids.clone()
    labels[:, :9] = -100
    labels[1, -5:] = -100
    return ids, labels


@pytest.mark.parametrize("name", ["qwen3_moe", "qwen2_moe", "olmoe", "mixtral"])
def test_moe_chunked_ce_matches_stock_float64(name):
    from unsloth_zoo.cpu import ops
    torch.manual_seed(0)
    model = _build(name).double().train()
    ids, labels = _batch()
    ref = model(input_ids = ids, labels = labels, num_items_in_batch = 53)
    assert ref.logits is not None
    ref.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    assert ops.patch_chunked_causal_lm_loss(model)
    model._unsloth_cpu_chunked_ce_active = True
    out = model(input_ids = ids, labels = labels, num_items_in_batch = 53)
    assert out.logits is None  # the chunked path ran
    out.loss.backward()
    torch.testing.assert_close(out.loss, ref.loss, rtol = 1e-6, atol = 1e-7)
    for n, p in model.named_parameters():
        if n in ref_grads:
            torch.testing.assert_close(p.grad, ref_grads[n], rtol = 1e-4, atol = 1e-6)


def test_moe_router_logits_keep_stock_forward():
    from unsloth_zoo.cpu import ops
    torch.manual_seed(0)
    ids, labels = _batch()
    # Router loss on at load: not patched.
    assert not ops.patch_chunked_causal_lm_loss(_build("qwen3_moe", aux = True))
    model = _build("qwen3_moe").train()
    assert ops.patch_chunked_causal_lm_loss(model)
    model._unsloth_cpu_chunked_ce_active = True
    asked = model(input_ids = ids, labels = labels, output_router_logits = True)
    assert asked.logits is not None and asked.aux_loss is not None
    model.config.output_router_logits = True
    late = model(input_ids = ids, labels = labels)
    assert late.logits is not None and late.aux_loss is not None
    model.config.output_router_logits = False
    model._unsloth_cpu_chunked_ce_active = False
    plain = model(input_ids = ids, labels = labels)
    assert plain.logits is not None  # outside the SFT step the forward is stock


def test_moe_chunked_ce_kill_switch(monkeypatch):
    from unsloth_zoo.cpu import ops
    monkeypatch.setenv("UNSLOTH_CPU_CHUNKED_CE", "0")
    assert not ops.patch_chunked_causal_lm_loss(_build("olmoe"))


def test_moe_ce_chunks_keep_at_least_1024_rows(monkeypatch):
    from unsloth_zoo.cpu.ops import _moe_ce_chunk_rows
    monkeypatch.delenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", raising = False)
    assert _moe_ce_chunk_rows(torch.empty(151936, 1)) == 1024
    assert _moe_ce_chunk_rows(torch.empty(1000, 1)) == 16 * 1024 * 1024 // 1000
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", "4096")
    assert _moe_ce_chunk_rows(torch.empty(151936, 1)) is None


def test_moe_chunked_ce_defers_to_trl_fused_lm_head(monkeypatch):
    from types import SimpleNamespace
    from unsloth_zoo.cpu import ops, trainer
    model = _build("qwen3_moe").train()
    assert ops.patch_chunked_causal_lm_loss(model)
    calls = []

    class Stock:
        def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
            calls.append(model._unsloth_cpu_chunked_ce_active if "_unsloth_cpu_chunked_ce_active" in vars(model) else None)
            return "stock"

    trainer._patch_sft_compute_loss(Stock)
    ids, labels = _batch()
    stub = Stock()
    stub.accelerator = None
    stub.args = SimpleNamespace(loss_type = "nll")
    monkeypatch.setattr(trainer, "_trl_fused_lm_head_available", lambda: True)
    assert stub.compute_loss(model, {"input_ids": ids, "labels": labels}) == "stock"
    assert calls == [None]  # TRL's fused head path, the MoE chunked loss never turned on
