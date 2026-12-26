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

"""Gemma 3n / Gemma 4 E2B, E4B: the gradient of the per-layer inputs is stacked once instead of added up per layer."""

import contextlib
import importlib

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

pytest.importorskip("transformers")
from unsloth_zoo.temporary_patches import per_layer_inputs as P

LAYERS, WIDTH, TOKENS = 6, 16, 24


class _FullSize(TorchDispatchMode):
    """Counts the results as large as all layers' inputs together."""

    def __init__(self):
        super().__init__()
        self.adds = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and tuple(out.shape) == (2, TOKENS, LAYERS, WIDTH):
            self.adds += func.overloadpacket.__name__ in ("add", "add_")
        return out


def _model(family, name):
    try:
        modeling = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        config = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    except ImportError:
        pytest.skip(f"this transformers has no {family}")
    kwargs = dict(
        vocab_size = 64, vocab_size_per_layer_input = 64, hidden_size = 32, hidden_size_per_layer_input = WIDTH,
        intermediate_size = 64, num_hidden_layers = LAYERS, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        layer_types = ["sliding_attention", "full_attention"] * (LAYERS // 2), num_kv_shared_layers = 0,
    )
    if family == "gemma3n":
        kwargs.update(intermediate_size = [64] * LAYERS, activation_sparsity_pattern = [0.0] * LAYERS, laurel_rank = 4)
    cls = getattr(modeling, name)
    torch.manual_seed(0)
    model = cls(getattr(config, name.replace("Model", "Config"))(**kwargs)).float().train()
    return cls, model


def _step(model, checkpointing):
    model.zero_grad(set_to_none = True)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": checkpointing == "reentrant"})
    else:
        model.gradient_checkpointing_disable()
    ids = torch.arange(2 * TOKENS).view(2, TOKENS) % 63 + 1
    out = model(input_ids = ids, use_cache = False).last_hidden_state
    count = _FullSize()
    # Unsloth's attention takes another path under a dispatch mode, so a non-reentrant replay would not match.
    with contextlib.nullcontext() if checkpointing == "non-reentrant" else count:
        out.square().mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, count.adds


@pytest.mark.parametrize("checkpointing", [None, "reentrant", "non-reentrant"])
@pytest.mark.parametrize("family, name", [("gemma4", "Gemma4TextModel"), ("gemma3n", "Gemma3nTextModel")])
def test_same_gradients_without_an_addition_per_layer(family, name, checkpointing, monkeypatch):
    cls, model = _model(family, name)
    P.patch_per_layer_input_gradient()
    patched = cls.__dict__["project_per_layer_inputs"]
    assert patched._unsloth_slices
    _step(model, checkpointing)  # Gemma 3n: the first step differs from all later ones in the last bit, also without this
    out, grads, adds = _step(model, checkpointing)
    monkeypatch.setattr(cls, "project_per_layer_inputs", patched.__wrapped__)
    before, expected, adds_before = _step(model, checkpointing)
    assert torch.equal(out, before)
    assert grads.keys() == expected.keys() and any("per_layer_model_projection" in n for n in grads)
    assert all(torch.equal(grads[n], expected[n]) for n in grads)
    if checkpointing != "non-reentrant":
        assert adds_before - adds == LAYERS - 1  # what is left belongs to the norm in front


def test_everything_but_the_layer_slices_is_the_tensor():
    tensor = torch.randn(2, 5, 3, 4, requires_grad = True)
    x = P._PerLayerInputs(tensor * 1)
    assert torch.equal(x[:, :, 1, :], tensor[:, :, 1, :]) and torch.equal(x[:, :, -1, :], tensor[:, :, -1, :])
    assert torch.equal(x[:, slice(-1, None), :, :], tensor[:, -1:]) and torch.equal(x[0], tensor[0])
    assert x.shape == tensor.shape and x.device == tensor.device
    assert torch.equal(torch.cat([x, x]), torch.cat([tensor, tensor]))


def test_plain_tensor_where_nothing_is_gained():
    project = P._read_as_slices(lambda self, embeds, rows = None: embeds * 1)
    embeds, rows = torch.randn(2, 5, 3, 4), torch.zeros(1)
    assert type(project(None, embeds, rows)) is torch.Tensor  # no gradient: generation, evaluation
    embeds.requires_grad_(True)
    assert type(project(None, embeds)) is torch.Tensor  # the caller adds the per-layer rows itself
    assert type(project(None, embeds, rows)) is P._PerLayerInputs
