# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""UCF runs only on the reentrant path; use_reentrant=None must mean reentrant."""

import warnings

import pytest
import torch
import torch.utils.checkpoint as torch_checkpoint


@pytest.fixture
def counted(monkeypatch):
    calls = []
    original = torch_checkpoint.CheckpointFunction

    class CountingCheckpointFunction(original):
        @staticmethod
        def forward(ctx, run_function, preserve_rng_state, *args):
            calls.append(1)
            return original.forward(ctx, run_function, preserve_rng_state, *args)

    monkeypatch.setattr(torch_checkpoint, "CheckpointFunction", CountingCheckpointFunction)
    return calls


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 32)
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.train()
    return model


def _step(model):
    ids = torch.randint(0, 64, (2, 8))
    model.get_input_embeddings().weight.requires_grad_(True)
    model(input_ids = ids, labels = ids).loss.backward()


def test_omitted_use_reentrant_is_reentrant_and_only_warns(counted):
    x = torch.randn(4, 4, requires_grad = True)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        torch_checkpoint.checkpoint(lambda t: t.sin() * 2, x).sum().backward()
    assert counted == [1], "use_reentrant=None no longer takes the reentrant CheckpointFunction"
    assert any("use_reentrant" in str(w.message) for w in caught)
    assert x.grad is not None


def test_set_gradient_checkpointing_default_reaches_the_reentrant_function(counted):
    pytest.importorskip("transformers")
    model = _tiny_llama()
    model._set_gradient_checkpointing()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _step(model)
    assert len(counted) == model.config.num_hidden_layers, counted


def test_gradient_checkpointing_enable_default_and_the_unsloth_checkpoint_swap(counted, monkeypatch):
    transformers = pytest.importorskip("transformers")
    import transformers.modeling_utils as modeling_utils
    from unsloth_zoo import gradient_checkpointing as zoo_gc
    model = _tiny_llama()
    model.gradient_checkpointing_enable()
    _step(model)
    major = int(transformers.__version__.split(".")[0])
    # transformers 5.x defaults to use_reentrant=False, bypassing UCF.
    assert (len(counted) > 0) == (major < 5), (transformers.__version__, counted)

    counted.clear()
    monkeypatch.setattr(modeling_utils, "checkpoint", zoo_gc.unsloth_checkpoint)
    monkeypatch.setattr(zoo_gc, "UnslothCheckpointFunction", torch_checkpoint.CheckpointFunction)
    model = _tiny_llama()
    model.gradient_checkpointing_enable()
    _step(model)
    assert len(counted) == model.config.num_hidden_layers, counted
