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
    # Another table in the file (a fine-tune loaded over it, a local edit) is left alone.
    model.table.weight = torch.nn.Parameter(parameter.detach() + 1, requires_grad = False)
    assert ops.map_tables_from_cache(model, resolve) == 0 and ops.map_tables_from_cache(model, lambda name: None) == 0
    del model.table, parameter  # nothing keeps the file mapped (Windows could not delete it)


def test_hub_models_and_local_folders_are_mapped(monkeypatch, tmp_path):
    import huggingface_hub
    asked = []
    (tmp_path / "x").write_text("")
    monkeypatch.setattr(loader, "map_tables_from_cache", lambda model, resolve: asked.append((resolve("x"), resolve("y"))) or 1)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, name, **kwargs: (repo, name))
    assert loader._map_cached_tables(None, str(tmp_path), None) == 1 and asked.pop() == (str(tmp_path / "x"), None)
    assert loader._map_cached_tables(None, "org/model", None, token = 1) == 1 and asked == [(None, None)]


def _saved_model_with_table(folder):
    import transformers
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False))
    model.model.table = torch.nn.Embedding(4096, 64).to(torch.bfloat16).requires_grad_(False)
    model.save_pretrained(folder)
    model.model.table._unsloth_bf16_table = True
    return model, model.model.table.weight.detach().clone()


@pytest.mark.parametrize("save", ["save_pretrained", "merged copy", "streamed merge"])
def test_a_save_into_the_mapped_folder_takes_the_table_back(tmp_path, monkeypatch, save):
    """Windows refuses to replace a mapped file. A save elsewhere keeps the mapping."""
    import copy
    import sys
    from safetensors.torch import load_file
    folder, other = tmp_path / "model", tmp_path / "other"
    model, want = _saved_model_with_table(folder)
    table, before = model.model.table, model.model.table.weight.data_ptr()
    assert loader._map_cached_tables(model, str(folder), None) == 1
    mapped = table.weight.data_ptr()
    assert mapped != before and torch.equal(table.weight, want)
    if sys.platform == "win32":  # what the save would run into
        with pytest.raises(OSError):
            open(folder / "model.safetensors", "wb")
    model.save_pretrained(other)
    assert table.weight.data_ptr() == mapped and table in ops._MAPPED_TABLES
    if save == "save_pretrained":
        model.save_pretrained(folder)
    elif save == "merged copy":
        copy.deepcopy(model).save_pretrained(folder)
    else:
        def stream(model, directory, *args, **kwargs):
            assert table not in ops._MAPPED_TABLES
            model.save_pretrained(directory)
            return True
        monkeypatch.setattr(loader, "_stream_merged_save", stream)
        loader._save_merged(model, str(folder), "merged_16bit")
    assert table.weight.data_ptr() != mapped and table not in ops._MAPPED_TABLES
    assert torch.equal(table.weight, want) and not table.weight.requires_grad
    assert torch.equal(load_file(folder / "model.safetensors")["model.table.weight"], want)
    assert ops.release_mapped_tables(folder) == 0 and ops.release_mapped_tables(tmp_path / "missing") == 0


def test_a_file_linked_into_the_folder_counts(tmp_path):
    model, want = _saved_model_with_table(tmp_path / "real")
    (tmp_path / "links").mkdir()
    try:
        (tmp_path / "links" / "model.safetensors").symlink_to(tmp_path / "real" / "model.safetensors")
    except OSError:
        pytest.skip(reason = "this Windows account may not create symbolic links")
    assert loader._map_cached_tables(model, str(tmp_path / "links"), None) == 1
    assert ops.release_mapped_tables(tmp_path / "links") == 1 and torch.equal(model.model.table.weight, want)
