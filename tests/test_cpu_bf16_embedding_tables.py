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
"""fp32 CPU training of a bf16 checkpoint keeps large frozen embedding tables in bf16, with an fp32 model's output."""

import copy
import math

import pytest
import torch

pytest.importorskip("transformers")

from unsloth_zoo.cpu import loader, ops  # noqa: E402


class ScaledEmbedding(torch.nn.Embedding):
    """Gemma's: the scale takes the weight's dtype, so in bf16 it would round."""

    def __init__(self, rows, width, scale):
        super().__init__(rows, width, padding_idx = rows - 1)
        self.register_buffer("scale", torch.tensor(scale), persistent = False)

    def forward(self, input_ids):
        return super().forward(input_ids) * self.scale.to(self.weight.dtype)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = ScaledEmbedding(50, 12, math.sqrt(7))
        self.embed = torch.nn.Embedding(50, 8)
        self.lm_head = torch.nn.Linear(8, 50, bias = False)
        self.lm_head.weight = self.embed.weight

    def get_output_embeddings(self):
        return self.lm_head

    def get_input_embeddings(self):
        return self.embed


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(ops, "_BF16_TABLE_MIN_NUMEL", 100)
    torch.manual_seed(0)
    return Model().bfloat16()


def test_output_is_the_fp32_model_s(model):
    want = copy.deepcopy(model).float()
    assert ops.keep_tables_in_bf16(model) == {id(model.table.weight)}
    ids = torch.tensor([[3, 49, 3], [7, 0, 49]])
    out = model.table(ids)
    assert out.dtype == torch.float32 and torch.equal(out, want.table(ids))
    assert model.table.weight.dtype == torch.bfloat16 and model.table.padding_idx == 49
    assert isinstance(model.table, ScaledEmbedding) and type(model.table).__name__ == "ScaledEmbedding"
    assert torch.equal(copy.deepcopy(model).table(ids), out)
    calls = []
    hook = model.table.register_forward_pre_hook(lambda module, args: calls.append(args[0]))
    model.table(ids)
    hook.remove()
    assert len(calls) == 1 and calls[0] is ids
    # A trainable copy (modules_to_save) and a widened table run their own forward.
    model.table.float()
    assert torch.equal(model.table(ids), want.table(ids))


def test_the_head_s_table_small_tables_and_max_norm_are_left_alone(model, monkeypatch):
    model.table.max_norm = 1.0
    assert ops.keep_tables_in_bf16(model) == set()
    model.table.max_norm = None
    monkeypatch.setattr(ops, "_BF16_TABLE_MIN_NUMEL", 601)
    assert ops.keep_tables_in_bf16(model) == set() and type(model.table) is ScaledEmbedding


def test_token_embeddings_stay_out_and_the_switch(model, monkeypatch):
    monkeypatch.setattr(model, "get_input_embeddings", lambda: model.table)
    assert ops.keep_tables_in_bf16(model) == set()
    monkeypatch.undo()
    monkeypatch.setattr(ops, "_BF16_TABLE_MIN_NUMEL", 100)
    monkeypatch.setenv("UNSLOTH_CPU_BF16_TABLES", "0")
    assert ops.keep_tables_in_bf16(model) == set() and type(model.table) is ScaledEmbedding


def test_a_trained_copy_is_fp32(model):
    ops.keep_tables_in_bf16(model)
    model.copy = copy.deepcopy(model.table)
    model.copy.weight.requires_grad_(True)
    assert ops.widen_trainable_tables(model) == 1
    assert model.copy.weight.dtype == torch.float32 and model.table.weight.dtype == torch.bfloat16
    model.copy(torch.tensor([1, 2])).sum().backward()
    assert model.copy.weight.grad.dtype == torch.float32


def test_every_fp32_load_path_keeps_the_table(model, monkeypatch):
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: False)
    other = copy.deepcopy(model)
    loader._compute_4bit_model_in(model, torch.float32)
    ops.store_frozen_linears_in_bf16(other)
    for m in (model, other):
        assert m.table.weight.dtype == torch.bfloat16
        assert m.embed.weight.dtype == m.lm_head.weight.dtype == torch.float32 and m.embed.weight is m.lm_head.weight


def test_buffers_rounded_by_a_bf16_load_are_refined():
    class Positions(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.register_buffer("freqs", value, persistent = False)

    class Net(Model):
        def __init__(self):
            super().__init__()
            self.positions = Positions(torch.tensor([1.0, 0.1]).bfloat16())
            self.other = Positions(torch.tensor([5.0]).bfloat16())  # not what _init_weights computes
            self.table.scale = torch.tensor(12 ** 0.5).bfloat16()

        def _init_weights(self, module):
            if isinstance(module, Positions):
                module.freqs.copy_(torch.tensor([1.0, 0.1])[:module.freqs.numel()])

    net = Net()
    assert loader._refine_rounded_buffers(net) == 2
    assert torch.equal(net.positions.freqs, torch.tensor([1.0, 0.1]))
    assert torch.equal(net.table.scale, torch.tensor(12 ** 0.5))
    assert net.other.freqs.dtype == torch.bfloat16 and float(net.other.freqs) == 5.0


@pytest.mark.parametrize("sharded", [False, True])
def test_a_table_is_mapped_from_the_cached_checkpoint(model, tmp_path, sharded):
    """What Windows does (transformers reads the file into private memory there)."""
    import json
    from safetensors.torch import save_file
    ops.keep_tables_in_bf16(model)
    state = {f"model.{k}": v.detach().clone() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    if sharded:
        save_file({k: v for k, v in state.items() if "table" in k}, tmp_path / "model-00002-of-00002.safetensors")
        save_file({k: v for k, v in state.items() if "table" not in k}, tmp_path / "model-00001-of-00002.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            k: f"model-0000{1 + ('table' in k)}-of-00002.safetensors" for k in state}}))
    else:
        save_file(state, tmp_path / "model.safetensors")

    def resolve(name):
        return str(tmp_path / name) if (tmp_path / name).exists() else None
    ids = torch.tensor([[3, 49, 3], [7, 0, 48]])
    want, before = model.table(ids), model.table.weight.data_ptr()
    parameter = model.table.weight
    assert ops.map_tables_from_cache(model, resolve) == 1
    assert model.table.weight is parameter and parameter.data_ptr() != before
    assert torch.equal(model.table(ids), want) and torch.equal(parameter, state["model.table.weight"])
    with torch.no_grad():  # a LoRA merge writes in place: this process only, never the file
        parameter[1] += 1
        assert torch.equal(parameter[1], state["model.table.weight"][1] + 1)
        parameter[1] = state["model.table.weight"][1]
    # Another table in the file (a fine-tune loaded over it, a local edit) is left alone.
    model.table.weight = torch.nn.Parameter(parameter.detach() + 1, requires_grad = False)
    assert ops.map_tables_from_cache(model, resolve) == 0 and ops.map_tables_from_cache(model, lambda name: None) == 0
    del model.table, parameter  # nothing keeps the file mapped (Windows could not delete it)


def test_only_hub_models_are_mapped(monkeypatch, tmp_path):
    import huggingface_hub
    asked = []
    monkeypatch.setattr(loader, "map_tables_from_cache", lambda model, resolve: asked.append(resolve("x")) or 1)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, name, **kwargs: (repo, name))
    assert loader._map_cached_tables(None, str(tmp_path), None) == 0 and asked == []
    assert loader._map_cached_tables(None, "org/model", None, token = 1) == 1 and asked == [None]


def test_a_nested_model_refines_its_own_buffers():
    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.width = 128
            self.register_buffer("scale", torch.tensor(128 ** -0.5).bfloat16(), persistent = False)

        def _init_weights(self, module):
            if isinstance(module, Text):
                module.scale.fill_(self.width ** -0.5)

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Text()

        _init_weights = Text._init_weights  # reads a width the outer model does not have

    net = Outer()
    assert loader._refine_rounded_buffers(net) == 1 and torch.equal(net.model.scale, torch.tensor(128 ** -0.5))


def test_transformers_4_loads_in_fp32():
    """It leaves Gemma 3n's per_layer_input_scale rounded after a bf16 load."""
    import transformers
    config = type("Config", (), {"vocab_size_per_layer_input": 8, "hidden_size_per_layer_input": 4})()
    assert loader._has_per_layer_table("x", config = config) == (int(transformers.__version__.split(".")[0]) >= 5)
