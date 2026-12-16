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

CONFIGS = {
    "one_writer": dict(kv_source_layers = [0, 1, 2, 2, 2, 5], no_rope_layers = [1] * 6),
    "writers_share_a_key": dict(kv_source_layers = [0, 0, 2, 2, 4, 4], no_rope_layers = [1, 1, 1, 1, 0, 0]),
}


def _model(layout, train_alpha = False):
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
    # Frozen: a trainable YaRN alpha (5.27+) makes reentrant checkpointing backprop the shared rotary cos/sin per layer.
    for name, param in model.named_parameters():
        if name.endswith("rotary_emb.alpha"):
            param.requires_grad_(train_alpha)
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


@pytest.fixture
def _rope_descriptor():
    layer = modeling.MistralLarge4TextDecoderLayer
    current = layer.__dict__.get("_gradient_checkpointing_func")
    if current is not None:
        delattr(layer, "_gradient_checkpointing_func")
    yield
    if "_gradient_checkpointing_func" in layer.__dict__:
        delattr(layer, "_gradient_checkpointing_func")
    if current is not None:
        layer._gradient_checkpointing_func = current


@pytest.fixture
def rope_patched(_rope_descriptor):
    zoo_ml4.patch_MistralLarge4TextDecoderLayer_trainable_rope()


@pytest.fixture
def rope_pristine(_rope_descriptor):
    pass


def _trainable_alpha_model(layout):
    model = _model(layout, train_alpha = True)
    alpha = [p for n, p in model.named_parameters() if n.endswith("rotary_emb.alpha")]
    if not alpha:
        pytest.skip(reason = "this transformers keeps the rotary alpha out of the parameters")
    return model


# Full fine-tuning trains the rotary alpha (an nn.Parameter on transformers 5.27+), which every layer reads.
@pytest.mark.parametrize("layout", list(CONFIGS))
@pytest.mark.parametrize("checkpointer", ["reentrant", "unsloth", "non_reentrant"])
@pytest.mark.parametrize("which", ["none", "readers"])
def test_trainable_rotary_alpha_grads_equal_uncheckpointed(patched, rope_patched, layout, checkpointer, which):
    model = _trainable_alpha_model(layout)
    reference = _grads(model)
    assert any(n.endswith("rotary_emb.alpha") for n in reference)
    grads = _grads(model, checkpointer, _kept(model, which))
    assert set(grads) == set(reference)
    for name, ref in reference.items():
        torch.testing.assert_close(grads[name], ref, rtol = 1e-12, atol = 1e-14, msg = name)


def test_without_the_patch_a_trainable_rotary_alpha_breaks_reentrant_checkpointing(patched, rope_pristine):
    model = _trainable_alpha_model("one_writer")
    with pytest.raises(RuntimeError, match = "second time"):
        _grads(model, "reentrant")


def test_rope_patch_wraps_a_checkpoint_set_before_it_and_is_idempotent(rope_pristine):
    model = _trainable_alpha_model("one_writer")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    zoo_ml4.patch_MistralLarge4TextDecoderLayer_trainable_rope()
    descriptor = modeling.MistralLarge4TextDecoderLayer.__dict__["_gradient_checkpointing_func"]
    zoo_ml4.patch_MistralLarge4TextDecoderLayer_trainable_rope()
    assert modeling.MistralLarge4TextDecoderLayer.__dict__["_gradient_checkpointing_func"] is descriptor
    assert all(layer._gradient_checkpointing_func._unsloth_mistral_large4_rope for layer in model.layers)
    # The instance keeps the assigned function: routing replay, block swap and the CPU trainer read it there.
    assert not any(hasattr(vars(layer)["_gradient_checkpointing_func"], "_unsloth_mistral_large4_rope") for layer in model.layers)
    model.train()
    ids = torch.randint(0, 256, (2, 24), generator = torch.Generator().manual_seed(1))
    model(input_ids = ids).last_hidden_state.pow(2).mean().backward()


def test_rope_patch_keeps_the_assigned_function_and_pickles(rope_patched):
    import functools
    import pickle
    model = _trainable_alpha_model("one_writer")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    layer = model.layers[0]
    assigned = vars(layer)["_gradient_checkpointing_func"]
    assert isinstance(assigned, functools.partial) and assigned.keywords == {"use_reentrant": True}
    # Read back and assigned again (a wrapper restoring what it found) stores the original, not a wrapper.
    layer._gradient_checkpointing_func = layer._gradient_checkpointing_func
    assert vars(layer)["_gradient_checkpointing_func"] is assigned
    # Readers that unwrap partials still reach torch's checkpoint and its use_reentrant.
    read = layer._gradient_checkpointing_func
    assert isinstance(read, functools.partial) and read.func is assigned.func and read.keywords == assigned.keywords
    copied = pickle.loads(pickle.dumps(layer))
    assert vars(copied)["_gradient_checkpointing_func"].keywords == {"use_reentrant": True}
    assert pickle.loads(pickle.dumps(read)).func is read.func
    del layer._gradient_checkpointing_func
    assert not hasattr(layer, "_gradient_checkpointing_func")
    with pytest.raises(AttributeError):
        del layer._gradient_checkpointing_func


def test_rope_patch_under_a_wrapper_that_records_the_layer_call(patched, rope_patched):
    # As routing replay does: wrap the function found in the instance dict, recording what the layer is called with.
    model = _trainable_alpha_model("one_writer")
    reference = _grads(model)
    model = copy.deepcopy(model).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    seen = []

    class Recording:
        def __init__(self, checkpoint):
            self.checkpoint = checkpoint

        def __call__(self, function, *args, **kwargs):
            seen.append(set(getattr(function, "keywords", {})))
            return self.checkpoint(function, *args, **kwargs)

    for layer in model.layers:
        layer._gradient_checkpointing_func = Recording(vars(layer)["_gradient_checkpointing_func"])
    ids = torch.randint(0, 256, (2, 24), generator = torch.Generator().manual_seed(1))
    model(input_ids = ids).last_hidden_state.pow(2).mean().backward()
    assert len(seen) == len(model.layers) and all("position_ids" in keys for keys in seen)
    for name, ref in reference.items():
        torch.testing.assert_close(dict(model.named_parameters())[name].grad, ref, rtol = 1e-12, atol = 1e-14, msg = name)
