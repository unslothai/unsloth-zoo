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

"""CPU auto checkpointing: when not every layer's activations fit, recompute only as many layers as needed."""

import pytest
import torch


class _GcArgs:
    def __init__(self, gc = True, length = 2048, batch = 2):
        self.gradient_checkpointing = gc
        self.max_length = length
        self.per_device_train_batch_size = batch


def _model(layers = 8, reentrant = False):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 256, hidden_size = 64, intermediate_size = 128, num_hidden_layers = layers,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 4096,
                         attn_implementation = "sdpa")
    model = LlamaForCausalLM(config)
    model._unsloth_cpu_gradient_checkpointing = "unsloth"
    model._unsloth_cpu_chunked_ce = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    return model


def _layer_bytes(model, args):
    from unsloth_zoo.cpu import trainer
    return trainer._activation_bytes_without_checkpointing(
        model, args.per_device_train_batch_size, args.max_length, True, parts = True)


def _states(model):
    # What the budget reserves first for gradients and AdamW states of the trainable weights.
    return sum(p.numel() * (2 * p.element_size() + 8) for p in model.parameters() if p.requires_grad)


def _flags(model):
    return [layer.gradient_checkpointing for layer in model.model.layers]


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("UNSLOTH_CPU_AUTO_GC", "UNSLOTH_CPU_PARTIAL_GC", "LOCAL_WORLD_SIZE", "UNSLOTH_CPU_CE_CHUNK_ELEMENTS"):
        monkeypatch.delenv(name, raising = False)
    return monkeypatch


@pytest.mark.parametrize("fit_layers", [1, 3, 6])
def test_partial_checkpointing_leaves_layers_out_by_budget(clean_env, fit_layers):
    from unsloth_zoo.cpu import trainer
    model = _model()
    args = _GcArgs()
    needed, loss, layers, kept, per_layer = _layer_bytes(model, args)
    # RAM for the loss, every layer's input, one recompute and fit_layers whole layers (budget = half of free RAM).
    budget = loss + layers * kept + per_layer + fit_layers * (per_layer - kept) + 1024
    clean_env.setattr(trainer, "available_ram", lambda: int(2 * budget) + _states(model))
    assert trainer._auto_cpu_gradient_checkpointing(model, args) is False
    assert _flags(model) == [True] * (layers - fit_layers) + [False] * fit_layers
    assert args.gradient_checkpointing is False  # the trainer must not re-enable every layer
    assert model._unsloth_cpu_partial_checkpointing == (layers - fit_layers, layers)


def test_partial_checkpointing_not_applied_without_room(clean_env):
    from unsloth_zoo.cpu import trainer
    model = _model()
    args = _GcArgs()
    needed, loss, layers, kept, per_layer = _layer_bytes(model, args)
    budget = loss + layers * kept + per_layer + (per_layer - kept) // 2
    clean_env.setattr(trainer, "available_ram", lambda: int(2 * budget) + _states(model))
    assert trainer._auto_cpu_gradient_checkpointing(model, args) is False
    assert _flags(model) == [True] * layers and args.gradient_checkpointing is True


@pytest.mark.parametrize("why", ["kill_switch", "reentrant", "auto_gc_off"])
def test_partial_checkpointing_opt_outs(clean_env, why):
    from unsloth_zoo.cpu import trainer
    model = _model(reentrant = why == "reentrant")
    if why == "kill_switch":
        clean_env.setenv("UNSLOTH_CPU_PARTIAL_GC", "0")
    if why == "auto_gc_off":
        clean_env.setenv("UNSLOTH_CPU_AUTO_GC", "0")
    args = _GcArgs()
    needed, loss, layers, kept, per_layer = _layer_bytes(model, args)
    clean_env.setattr(trainer, "available_ram", lambda: int(needed) + _states(model))
    assert not trainer._auto_cpu_gradient_checkpointing(model, args)
    assert _flags(model) == [True] * layers and args.gradient_checkpointing is True
    if why == "kill_switch":  # the same budget leaves layers out by default
        clean_env.delenv("UNSLOTH_CPU_PARTIAL_GC")
        trainer._auto_cpu_gradient_checkpointing(model, args)
        assert False in _flags(model) and args.gradient_checkpointing is False


def test_partial_checkpointing_keeps_loss_and_grads_and_skips_recompute(clean_env):
    """Same loss and gradients bit for bit as checkpointing every layer; the layers left out run forward once."""
    from unsloth_zoo.cpu import trainer
    full, partial = _model(), _model()
    partial.load_state_dict(full.state_dict())
    args = _GcArgs(length = 64)
    needed, loss, layers, kept, per_layer = _layer_bytes(partial, args)
    clean_env.setattr(trainer, "available_ram", lambda: int(2 * (loss + layers * kept + per_layer + 4 * (per_layer - kept) + 1024)) + _states(partial))
    trainer._auto_cpu_gradient_checkpointing(partial, args)
    assert _flags(partial) == [True] * 4 + [False] * 4
    calls = {"full": [0] * layers, "partial": [0] * layers}
    for name, model in (("full", full), ("partial", partial)):
        for index, layer in enumerate(model.model.layers):
            # On the MLP: transformers 5.x keeps the decoder layer's own hooks outside the checkpoint.
            layer.mlp.register_forward_pre_hook(lambda module, inputs, i = index, n = name: calls[n].__setitem__(i, calls[n][i] + 1))
    ids = torch.randint(0, 256, (2, 64), generator = torch.Generator().manual_seed(1))
    results = []
    for model in (full, partial):
        model.train()
        out = model(input_ids = ids, labels = ids)
        out.loss.backward()
        results.append((out.loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}))
    assert torch.equal(results[0][0], results[1][0])
    for name, grad in results[0][1].items():
        assert torch.equal(grad, results[1][1][name]), name
    assert calls["full"] == [2] * layers
    assert calls["partial"] == [2] * 4 + [1] * 4


def _budget_ram(clean_env, model, args, fit_layers):
    from unsloth_zoo.cpu import trainer
    needed, loss, layers, kept, per_layer = _layer_bytes(model, args)
    budget = loss + layers * kept + per_layer + fit_layers * (per_layer - kept)
    if fit_layers >= 1:
        budget += 1024
    clean_env.setattr(trainer, "available_ram", lambda: int(2 * budget) + _states(model))
    return layers


@pytest.mark.parametrize("second_fit", [3, 0])
def test_partial_checkpointing_decided_again_by_each_trainer(clean_env, second_fit):
    from unsloth_zoo.cpu import trainer
    model = _model(layers = 6)
    layers = _budget_ram(clean_env, model, _GcArgs(), 3)
    first = _GcArgs()
    trainer._auto_cpu_gradient_checkpointing(model, first)
    assert _flags(model) == [True] * 3 + [False] * 3 and first.gradient_checkpointing is False
    _budget_ram(clean_env, model, _GcArgs(), second_fit)
    second = _GcArgs()
    trainer._auto_cpu_gradient_checkpointing(model, second)
    if second_fit:
        assert _flags(model) == [True] * 3 + [False] * 3 and second.gradient_checkpointing is False
    else:
        assert _flags(model) == [True] * layers and second.gradient_checkpointing is True
        assert not hasattr(model, "_unsloth_cpu_partial_checkpointing")


def test_for_training_true_checkpoints_every_layer_after_partial(clean_env):
    from unsloth_zoo.cpu import trainer
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _model(layers = 6)
    _budget_ram(clean_env, model, _GcArgs(), 3)
    trainer._auto_cpu_gradient_checkpointing(model, _GcArgs())
    assert False in _flags(model)
    FastCPUModel.for_training(model, use_gradient_checkpointing = True)
    assert _flags(model) == [True] * 6
    assert not hasattr(model, "_unsloth_cpu_partial_checkpointing")


def test_selective_checkpointing_keeps_trainer_checkpointing_on(clean_env):
    # TRL's selective activation checkpointing raises when gradient_checkpointing was switched off.
    from unsloth_zoo.cpu import trainer
    model = _model(layers = 6)
    args = _GcArgs()
    args.gradient_checkpointing_kwargs = {"selective": True}
    _budget_ram(clean_env, model, args, 3)
    assert trainer._auto_cpu_gradient_checkpointing(model, args) is None
    assert _flags(model) == [True] * 6 and args.gradient_checkpointing is True


@pytest.mark.parametrize("attr", ["gradient_checkpointing_kwargs", "activation_checkpointing_kwargs"])
@pytest.mark.parametrize("every", [None, 2])
@pytest.mark.parametrize("supported", [True, False])
def test_explicit_checkpoint_interval_is_left_to_the_trainer(clean_env, attr, every, supported):
    # Without native or Core support, keep the RAM heuristic.
    from unsloth_zoo.cpu import trainer
    model = _model(layers = 4)
    args = _GcArgs()
    setattr(args, attr, {"use_reentrant": False, **({} if every is None else {"every_n_layers": every})})
    clean_env.setattr(trainer, "available_ram", lambda: 1 << 50)
    clean_env.setattr(trainer, "_checkpoint_interval_supported", lambda: supported)
    result = trainer._auto_cpu_gradient_checkpointing(model, args)
    if every is None or not supported:
        assert result is True and args.gradient_checkpointing is False
    else:
        assert result is None
        assert args.gradient_checkpointing is True
        assert model.is_gradient_checkpointing
        assert not hasattr(model, "_unsloth_cpu_partial_checkpointing")


def test_checkpoint_interval_probe_matches_transformers():
    import inspect
    from transformers import PreTrainedModel
    from unsloth_zoo.cpu import trainer
    methods = [getattr(PreTrainedModel, name) for name in ("activation_checkpointing_enable", "gradient_checkpointing_enable")
               if hasattr(PreTrainedModel, name)]
    assert trainer._checkpoint_interval_supported() is any(
        getattr(fn, "_unsloth_gc_kwargs", False) or "every_n_layers" in inspect.signature(fn).parameters
        for fn in methods
    )


def test_checkpoint_interval_probe_recognizes_core_wrapper(monkeypatch):
    from transformers import PreTrainedModel
    from unsloth_zoo.cpu import trainer

    def legacy(self, gradient_checkpointing_kwargs = None):
        pass

    monkeypatch.delattr(PreTrainedModel, "activation_checkpointing_enable", raising = False)
    monkeypatch.setattr(PreTrainedModel, "gradient_checkpointing_enable", legacy, raising = False)
    probe = trainer._checkpoint_interval_supported.__wrapped__  # avoid caching the temporary methods
    assert not probe()
    legacy._unsloth_gc_kwargs = True
    assert probe()
