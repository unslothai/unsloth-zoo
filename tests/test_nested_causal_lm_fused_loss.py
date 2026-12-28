# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Llama 4 and Nemotron 3 Omni keep their head in self.language_model: labels given to the outer forward still get the
fused loss, with the loss and gradients of the full logits."""

import importlib
import inspect

import pytest
import torch

pytest.importorskip("transformers")
from unsloth_zoo import compiler
from unsloth_zoo.fused_losses import forward_install as fi

VOCAB = 64


def _llama4():
    from transformers import Llama4Config, Llama4ForConditionalGeneration

    text = dict(
        vocab_size = VOCAB, hidden_size = 32, intermediate_size = 64, intermediate_size_mlp = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, num_local_experts = 2, num_experts_per_tok = 1,
        interleave_moe_layer_step = 1, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
    )
    vision = dict(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2, image_size = 28,
        patch_size = 14, projector_input_dim = 32, projector_output_dim = 32, vision_output_dim = 32,
    )
    config = Llama4Config(text_config = text, vision_config = vision, boi_token_index = 60, eoi_token_index = 61,
                          image_token_index = 62)
    return Llama4ForConditionalGeneration, config


def _omni():
    module = pytest.importorskip("transformers.models.nemotron_h_omni")
    text = dict(
        vocab_size = VOCAB, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
        hybrid_override_pattern = "*-", num_key_value_heads = 2, head_dim = 8, pad_token_id = 0, bos_token_id = 1,
        eos_token_id = 2,
    )
    vision = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
                  image_size = 28, patch_size = 14, video_temporal_patch_size = 2)
    config = module.NemotronH_Omni_Reasoning_V3_Config(llm_config = text, vision_config = vision,
                                                       use_audio_in_video = False)
    return module.NemotronH_Omni_Reasoning_V3, config


@pytest.fixture(params = [_llama4, _omni], ids = ["llama4", "nemotron_h_omni"])
def model(request, monkeypatch):
    cls, config = request.param()
    torch.manual_seed(0)
    model = cls(config).train()
    source, route, support = compiler.fused_lm_head_forward(cls.__name__, cls, cls.__module__, inspect.getsource(cls.forward))
    assert (route, support) == ("nested", True)
    mask_padding = "mask_padding = True" in source.splitlines()[0]
    monkeypatch.setattr(cls, "forward", fi.nested_causal_lm_loss(mask_padding)(cls.forward))
    # Without a fused branch in the inner model the hidden states route returns plain logits.
    assert fi.install_for_class(type(model.language_model))
    fi.mark_model(model)
    fi.mark_model(model.language_model)
    monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES", raising = False)
    return model


def _batch(padded = True):
    ids = torch.randint(3, 60, (2, 12), generator = torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    labels = ids.clone()
    labels[1, :3] = -100
    if padded:
        mask[0, -3:] = 0
    return dict(input_ids = ids, attention_mask = mask, labels = labels)


def _run(model, monkeypatch, full, **extra):
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1" if full else "0")
    model.zero_grad()
    out = model(**{**_batch(), **extra})
    out.loss.backward()
    return out, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_loss_and_gradients_equal_the_full_logits(model, monkeypatch):
    full, expected = _run(model, monkeypatch, True)
    fused, grads = _run(model, monkeypatch, False)
    assert full.logits.shape == (2, 12, VOCAB)
    assert not isinstance(fused.logits, torch.Tensor) or fused.logits.numel() == 0
    torch.testing.assert_close(fused.loss, full.loss, rtol = 1e-5, atol = 1e-6)
    assert grads.keys() == expected.keys() and any("embed" in n for n in grads)
    for name, grad in expected.items():
        torch.testing.assert_close(grads[name], grad, rtol = 1e-3, atol = 1e-6, msg = name)


@pytest.mark.parametrize("use_reentrant", [None, True, False])
def test_compiled_layers_and_checkpointing_keep_the_fused_loss(model, monkeypatch, use_reentrant):
    full, expected = _run(model, monkeypatch, True)
    layers = [m for m in model.language_model.modules() if type(m).__name__ in ("Llama4TextDecoderLayer", "NemotronHBlock")]
    assert len(layers) == 2
    for layer in layers:
        layer.compile(backend = "eager")
    if use_reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": use_reentrant})
        model.enable_input_require_grads()
    for _ in range(2):
        fused, grads = _run(model, monkeypatch, False)
        assert not isinstance(fused.logits, torch.Tensor) or fused.logits.numel() == 0
        torch.testing.assert_close(fused.loss, full.loss, rtol = 1e-5, atol = 1e-6)
    for name, grad in grads.items():
        torch.testing.assert_close(grad, expected[name], rtol = 1e-3, atol = 1e-6, msg = name)


def test_compiling_the_whole_model_trains(model, monkeypatch):
    full, _ = _run(model, monkeypatch, True)
    model.compile(backend = "eager")
    for _ in range(2):
        out, grads = _run(model, monkeypatch, False)
    torch.testing.assert_close(out.loss, full.loss, rtol = 1e-5, atol = 1e-6)
    assert grads


def test_the_labels_of_the_caller_stay_as_they_are(model, monkeypatch):
    batch = _batch()
    before = batch["labels"].clone()
    _run(model, monkeypatch, False, labels = batch["labels"])
    assert torch.equal(batch["labels"], before)
    assert not model.language_model._forward_pre_hooks and not model.language_model._forward_hooks


def test_num_items_in_batch_is_the_divisor(model, monkeypatch):
    one = _run(model, monkeypatch, False, num_items_in_batch = torch.tensor(10))[0].loss
    two = _run(model, monkeypatch, False, num_items_in_batch = torch.tensor(20))[0].loss
    torch.testing.assert_close(one, two * 2)


def test_a_custom_loss_function_is_called_with_full_logits(model, monkeypatch):
    if "self.loss_function(" not in inspect.getsource(inspect.unwrap(type(model).forward)):
        pytest.skip(reason = "Llama 4 in Transformers 4 computes its loss inline, not with loss_function")
    seen = []

    def loss_function(logits, labels, *args, **kwargs):
        seen.append(tuple(logits.shape))
        return logits.float().mean()

    model.loss_function = loss_function
    _run(model, monkeypatch, False)
    assert seen and seen[0][-1] == VOCAB


def test_hidden_states_route_ignores_the_labels(model, monkeypatch):
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "1")
    out = model(**_batch())
    assert out.loss is None
    assert out.logits.shape == (2, 12, 32)


def test_logits_to_keep_as_a_tensor_gives_the_full_logits(model, monkeypatch):
    out, _ = _run(model, monkeypatch, False, logits_to_keep = torch.arange(12))
    assert out.logits.shape == (2, 12, VOCAB)


def test_a_config_that_asks_for_tuples(model, monkeypatch):
    if type(model).__name__.startswith("Llama4"):
        pytest.skip(reason = "Llama 4 itself stops with this config in Transformers 5")
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "0")
    model.config.return_dict = False
    out = model(**_batch())
    assert isinstance(out, tuple) and out[1].shape == (2, 12, VOCAB)


def test_the_loss_after_a_resize_without_a_fused_inner_model(model, monkeypatch):
    from transformers.loss.loss_utils import ForCausalLMLoss

    model.language_model.resize_token_embeddings(VOCAB + 8)
    model.config.get_text_config().vocab_size = VOCAB + 8
    model.language_model.vocab_size = VOCAB  # as after a resize of the outer model
    full, _ = _run(model, monkeypatch, True)
    model.language_model.loss_function = lambda *args, **kwargs: ForCausalLMLoss(*args, **kwargs)
    nested, _ = _run(model, monkeypatch, False)
    torch.testing.assert_close(nested.loss, full.loss, rtol = 1e-5, atol = 1e-6)


def test_router_logits_that_never_come_count_as_zero(monkeypatch):
    cls, config = _llama4()
    monkeypatch.setattr(cls, "forward", fi.nested_causal_lm_loss()(cls.forward))
    model = cls(config)
    assert model(**_batch(), output_router_logits = True).aux_loss == 0
    assert not hasattr(model(**_batch()), "aux_loss")


def test_plain_models_keep_their_logits(model, monkeypatch):
    monkeypatch.setattr(fi, "_fuses_model", lambda module: False)
    out, _ = _run(model, monkeypatch, False)
    assert out.logits.shape == (2, 12, VOCAB)


@pytest.mark.parametrize("module, name", [
    ("qwen2_audio", "Qwen2AudioForConditionalGeneration"),  # stretches the labels itself or has its own head
    ("voxtral", "VoxtralForConditionalGeneration"),  # hands the labels on already
    ("llama4", "Llama4ForCausalLM"),
    ("llava", "LlavaForConditionalGeneration"),
])
def test_other_models_take_another_route(module, name):
    cls = getattr(importlib.import_module(f"transformers.models.{module}.modeling_{module}"), name)
    assert not fi._nested_causal_lm(cls, inspect.getsource(cls.forward))


def test_the_head_inside_language_model_is_found(monkeypatch):
    from transformers import PreTrainedModel
    from unsloth_zoo.patching_utils import _expose_nested_lm_head

    llama = _llama4()
    assert not _expose_nested_lm_head(llama[0](llama[1]))  # finds its head itself
    cls, config = _omni()
    for name in ("get_output_embeddings", "set_output_embeddings"):
        # Undone at the end, also what _expose_nested_lm_head sets.
        monkeypatch.setattr(cls, name, getattr(PreTrainedModel, name), raising = False)
    model = cls(config)
    assert model.get_output_embeddings() is None
    assert _expose_nested_lm_head(model) and not _expose_nested_lm_head(model)
    head = model.language_model.lm_head
    assert model.get_output_embeddings() is head
    new = torch.nn.Linear(head.in_features, head.out_features, bias = False)
    model.set_output_embeddings(new)
    assert model.language_model.lm_head is new
    model.resize_token_embeddings(VOCAB + 8)
    assert model.get_input_embeddings().weight.shape[0] == model.get_output_embeddings().weight.shape[0] == VOCAB + 8


@pytest.mark.parametrize("has_table, tie", [(False, None), (True, True), (True, False)])
def test_a_config_that_wrongly_says_tied_keeps_its_head(has_table, tie):
    from transformers import LlamaConfig, LlamaForCausalLM, PretrainedConfig, PreTrainedModel
    from unsloth_zoo.patching_utils import _expose_nested_lm_head

    class Outer(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.language_model = LlamaForCausalLM(LlamaConfig(
                vocab_size = VOCAB, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 4,
                tie_word_embeddings = False))

        if has_table:
            def get_input_embeddings(self):
                return self.language_model.get_input_embeddings()

    config = PretrainedConfig()
    if tie is not None:
        config.tie_word_embeddings = tie
    model = Outer(config)
    exposed = _expose_nested_lm_head(model)
    if has_table:
        assert exposed is not tie
    model.tie_weights()
    assert model.language_model.lm_head.weight is not model.language_model.model.embed_tokens.weight
