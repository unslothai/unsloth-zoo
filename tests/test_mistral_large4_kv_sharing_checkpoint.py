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

import copy

import pytest
import torch

modeling = pytest.importorskip("transformers.models.mistral_large4.modeling_mistral_large4")
from transformers.models.mistral_large4.configuration_mistral_large4 import MistralLarge4TextConfig

from unsloth_zoo.gradient_checkpointing import Unsloth_Gradient_Checkpointer
from unsloth_zoo.temporary_patches import mistral_large4 as zoo_ml4

# kv_source_layers: one writer with two readers, and three writers sharing the "rope" key (2 rope, 1 nope).
CONFIGS = {
    "one_writer": dict(kv_source_layers = [0, 1, 2, 2, 2, 5], no_rope_layers = [1] * 6),
    "writers_share_a_key": dict(kv_source_layers = [0, 0, 2, 2, 4, 4], no_rope_layers = [1, 1, 1, 1, 0, 0]),
}


def _model(layout):
    torch.manual_seed(0)
    config = MistralLarge4TextConfig(
        vocab_size = 256, hidden_size = 64, intermediate_size = 128, moe_intermediate_size = 32, num_hidden_layers = 6,
        num_attention_heads = 2, num_key_value_heads = 2, n_routed_experts = 4, num_experts_per_tok = 2,
        kv_lora_rank = 16, qk_rope_head_dim = 8, v_head_dim = 16, qk_nope_head_dim = 8, head_dim = 8, index_topk = 8,
        index_head_dim = 8, index_n_heads = 2, max_position_embeddings = 256, first_k_dense_replace = 1,
        **CONFIGS[layout],
    )
    config._attn_implementation = "eager"
    # fp64 grouped_mm is CPU-unsupported on torch < 2.11.
    config._experts_implementation = "eager"
    model = modeling.MistralLarge4TextModel(config).double()
    # 5.27+ makes the YaRN alpha a parameter; trainable, it gives the rotary cos / sin (shared by every layer) a
    # graph that reentrant checkpointing backpropagates through once per layer. Frozen here, as in LoRA.
    for name, param in model.named_parameters():
        if name.endswith("rotary_emb.alpha"):
            param.requires_grad_(False)
    return model


def _grads(model, checkpointer = None, kept = ()):
    model = copy.deepcopy(model).train()
    if checkpointer is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": checkpointer != "non_reentrant"})
        for i, layer in enumerate(model.layers):
            if checkpointer == "unsloth":
                layer._gradient_checkpointing_func = Unsloth_Gradient_Checkpointer.apply
            layer.gradient_checkpointing = i not in kept
    ids = torch.randint(0, 256, (2, 24), generator = torch.Generator().manual_seed(1))
    model(input_ids = ids).last_hidden_state.pow(2).mean().backward()
    return {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def _kept(model, which):
    attn = [layer.self_attn for layer in model.layers]
    if which == "none":
        return ()
    if which == "readers":
        return tuple(i for i, a in enumerate(attn) if a.is_kv_shared_layer)
    # Every layer but the writers: what unsloth's "max" keep plan leaves checkpointed.
    return tuple(i for i, a in enumerate(attn) if not a.store_full_length_kv)


@pytest.fixture
def patched():
    current = modeling.MistralLarge4TextAttention.forward
    zoo_ml4.patch_MistralLarge4TextAttention_kv_sharing()
    assert getattr(modeling.MistralLarge4TextAttention.forward, "_unsloth_mistral_large4_kv_sharing", False)
    yield
    modeling.MistralLarge4TextAttention.forward = current


@pytest.fixture
def pristine():
    current = modeling.MistralLarge4TextAttention.forward
    modeling.MistralLarge4TextAttention.forward = zoo_ml4._MISTRAL_LARGE4_ATTENTION_FORWARD.get("original", current)
    yield
    modeling.MistralLarge4TextAttention.forward = current


@pytest.mark.parametrize("layout", list(CONFIGS))
@pytest.mark.parametrize("checkpointer", ["reentrant", "unsloth", "non_reentrant"])
@pytest.mark.parametrize("which", ["none", "readers", "all_but_writers"])
def test_checkpointed_grads_equal_uncheckpointed(patched, layout, checkpointer, which):
    model = _model(layout)
    reference = _grads(model)
    grads = _grads(model, checkpointer, _kept(model, which))
    assert set(grads) == set(reference)
    for name, ref in reference.items():
        assert torch.equal(grads[name], ref), (name, float((grads[name] - ref).abs().max()))


@pytest.mark.parametrize("layout", list(CONFIGS))
def test_without_the_patch_a_checkpointed_writer_loses_the_readers_gradient(pristine, layout):
    model = _model(layout)
    reference = _grads(model)
    grads = _grads(model, "reentrant", _kept(model, "all_but_writers"))
    assert any(float((grads[n] - r).abs().max()) > 1e-6 * float(r.abs().max()) for n, r in reference.items())


def test_the_patch_is_idempotent(patched):
    forward = modeling.MistralLarge4TextAttention.forward
    zoo_ml4.patch_MistralLarge4TextAttention_kv_sharing()
    assert modeling.MistralLarge4TextAttention.forward is forward
