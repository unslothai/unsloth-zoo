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
import pytest
import torch


def _tiny(layer_types = None, attn = "sdpa"):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    kwargs = dict(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                  num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, attn_implementation = attn)
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(**kwargs)).train()


def _batch(length, lengths):
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 128, (len(lengths), length), generator = g)
    mask = torch.zeros(len(lengths), length, dtype = torch.long)
    for b, n in enumerate(lengths):
        mask[b, :n] = 1
    labels = ids.clone()
    labels[mask == 0] = -100
    return ids, mask, labels


def _step(model, ids, mask, labels, **kwargs):
    out = model(input_ids = ids, attention_mask = mask, labels = labels, **kwargs)
    out.loss.backward()
    return out.loss.detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


@pytest.fixture
def ops(monkeypatch):
    from unsloth_zoo.cpu import ops
    monkeypatch.delenv("UNSLOTH_CPU_SDPA_CAUSAL_PAD", raising = False)
    monkeypatch.setattr(ops, "COMPILED_CAUSAL_PAD_ENGAGED", [0])
    return ops


def test_right_padded_rows(ops):
    _, mask, _ = _batch(600, (600, 571))
    assert ops._right_padded_rows(mask)
    assert ops._right_padded_rows(mask.bool())
    assert not ops._right_padded_rows(mask.flip(-1))
    assert not ops._right_padded_rows(mask[:, :512])
    hole = mask.clone(); hole[0, 10] = 0
    assert not ops._right_padded_rows(hole)
    empty = mask.clone(); empty[1] = 0
    assert not ops._right_padded_rows(empty)
    assert not ops._right_padded_rows(mask.float())


def test_hook_drops_mask_with_identical_loss_and_grads(ops):
    ids, mask, labels = _batch(600, (600, 571))
    reference = _step(_tiny(), ids, mask, labels)
    model = _tiny()
    assert ops.drop_right_pad_mask_before_compiled_layers(model.model)
    assert not ops.drop_right_pad_mask_before_compiled_layers(model.model)
    result = _step(model, ids, mask, labels)
    assert ops.COMPILED_CAUSAL_PAD_ENGAGED[0] == 1
    torch.testing.assert_close(result[0], reference[0], rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(result[1], reference[1], rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize("case", ["short", "left", "eval", "no_grad", "positions", "eager_attn", "env_off"])
def test_hook_declines(ops, monkeypatch, case):
    length, lengths = (300, (300, 250)) if case == "short" else (600, (600, 571))
    ids, mask, labels = _batch(length, lengths)
    if case == "left":
        mask = mask.flip(-1)
        labels = labels.flip(-1)
    if case == "env_off":
        monkeypatch.setenv("UNSLOTH_CPU_SDPA_CAUSAL_PAD", "0")
    model = _tiny(attn = "eager" if case == "eager_attn" else "sdpa")
    installed = ops.drop_right_pad_mask_before_compiled_layers(model.model)
    assert installed == (case != "env_off")
    kwargs = {}
    if case == "positions":
        kwargs["position_ids"] = torch.arange(length).flip(0).expand(len(lengths), -1)
    if case == "eval":
        model.eval()
    if case == "no_grad":
        with torch.no_grad():
            model(input_ids = ids, attention_mask = mask)
    else:
        model(input_ids = ids, attention_mask = mask, labels = labels, **kwargs)
    assert ops.COMPILED_CAUSAL_PAD_ENGAGED[0] == 0


def test_bidirectional_layers_decline(ops):
    model = _tiny()
    model.model.layers[0].self_attn.is_causal = False
    assert not ops.drop_right_pad_mask_before_compiled_layers(model.model)


def test_bidirectional_config_declines(ops):
    ids, mask, labels = _batch(600, (600, 571))
    model = _tiny()
    model.config.is_causal = False
    assert ops.drop_right_pad_mask_before_compiled_layers(model.model)
    model(input_ids = ids, attention_mask = mask, labels = labels)
    assert ops.COMPILED_CAUSAL_PAD_ENGAGED[0] == 0


def test_arange_positions_still_engage(ops):
    ids, mask, labels = _batch(600, (600, 571))
    model = _tiny()
    ops.drop_right_pad_mask_before_compiled_layers(model.model)
    _step(model, ids, mask, labels, position_ids = torch.arange(600).expand(2, -1))
    assert ops.COMPILED_CAUSAL_PAD_ENGAGED[0] == 1


def test_compiled_layers_install_the_hook(ops):
    from unsloth_zoo.cpu.loader import _compile_layers
    ids, mask, labels = _batch(600, (600, 571))
    reference = _step(_tiny(), ids, mask, labels)
    model = _tiny()
    assert _compile_layers(model) == 2
    result = _step(model, ids, mask, labels)
    assert ops.COMPILED_CAUSAL_PAD_ENGAGED[0] == 1
    torch.testing.assert_close(result[0], reference[0], rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(result[1], reference[1], rtol = 1e-4, atol = 1e-5)
