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

"""Tokens added to Gemma 4 E2B / E4B: the frozen per-layer table grows too, and its new rows must survive a reload
of the adapter and the merged export. CPU only."""

from __future__ import annotations

import json

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
if not hasattr(transformers, "Gemma4TextConfig"):
    pytest.skip(reason = "Gemma 4 needs transformers >= 5.5", allow_module_level = True)

from safetensors.torch import load_file  # noqa: E402

import unsloth_zoo  # noqa: E402, F401
from unsloth_zoo.saving_utils import merge_and_overwrite_lora  # noqa: E402
from unsloth_zoo.temporary_patches.gemma4 import patch_added_token_per_layer_rows  # noqa: E402

VOCAB, GROWN, PAD = 64, 67, 3
IDS = torch.tensor([[5, 64, 9, 65, 11, 66]])


def _base(path):
    patch_added_token_per_layer_rows()
    torch.manual_seed(0)
    config = transformers.Gemma4TextConfig(
        vocab_size = VOCAB, vocab_size_per_layer_input = VOCAB, hidden_size = 32, hidden_size_per_layer_input = 8,
        intermediate_size = 48, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
        layer_types = ["sliding_attention", "full_attention"], pad_token_id = PAD, bos_token_id = 1, eos_token_id = 2,
        num_kv_shared_layers = 0, initializer_range = 0.3,  # large enough for the per-layer path to show in the logits
    )
    model = transformers.Gemma4ForCausalLM(config)
    with torch.no_grad(): model.get_per_layer_input_embeddings().weight.normal_()  # released tables: the pad row is an ordinary row
    model.save_pretrained(path)
    return transformers.AutoModelForCausalLM.from_pretrained(path, dtype = torch.float32)


def _table(model):
    return model.get_per_layer_input_embeddings().weight


def _train_resized(path, rows = GROWN):
    model = _base(path)
    model.resize_token_embeddings(rows, mean_resizing = False)  # as add_new_tokens
    model = peft.get_peft_model(model, peft.LoraConfig(
        r = 2, lora_alpha = 4, target_modules = ["q_proj", "v_proj"], modules_to_save = ["embed_tokens"],
        ensure_weight_tying = True, task_type = "CAUSAL_LM",
    ))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad: p.add_(torch.randn_like(p) * 0.1)
    return model.eval()


def _logits(model, ids = IDS):
    with torch.no_grad(): return model.eval()(input_ids = ids).logits


def test_added_rows_are_the_pad_row_and_the_same_on_every_resize(tmp_path):
    tables = []
    for _ in range(2):
        model = _base(tmp_path / "base")
        before = _table(model).detach().clone()
        model.resize_token_embeddings(GROWN)
        tables.append(_table(model).detach())
    assert torch.equal(tables[0], tables[1])
    assert torch.equal(tables[0][:VOCAB], before)
    assert torch.equal(tables[0][VOCAB:], before[PAD].expand(GROWN - VOCAB, -1))


def test_shrinking_and_same_size_resizes_keep_the_rows(tmp_path):
    model = _base(tmp_path / "base")
    before = _table(model).detach().clone()
    model.resize_token_embeddings(VOCAB)
    assert torch.equal(_table(model), before)
    model.resize_token_embeddings(VOCAB - 8)
    assert torch.equal(_table(model), before[: VOCAB - 8])


def test_growing_never_computes_the_mean_of_the_per_layer_table(tmp_path, monkeypatch):
    model = _base(tmp_path / "base")
    widths = []
    original = transformers.PreTrainedModel._init_added_embeddings_weights_with_mean
    def record(self, old_embeddings, *args, **kwargs):
        widths.append(old_embeddings.weight.shape[1])
        return original(self, old_embeddings, *args, **kwargs)
    monkeypatch.setattr(transformers.PreTrainedModel, "_init_added_embeddings_weights_with_mean", record)
    model.resize_token_embeddings(GROWN)  # mean_resizing = True, as the loader calls it
    assert set(widths) == {model.get_input_embeddings().weight.shape[1]}
    assert not _table(model).isnan().any() and _logits(model).isfinite().all()


def test_adapter_reload_scores_added_tokens_as_trained(tmp_path):
    model = _train_resized(tmp_path / "base")
    # The full model's config has no top level vocab_size, so PEFT does not see the resize and saves no per-layer table.
    model.save_pretrained(tmp_path / "adapter", save_embedding_layers = False)
    base = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype = torch.float32)
    base.resize_token_embeddings(GROWN)  # as the loader does for an adapter with added tokens
    reloaded = peft.PeftModel.from_pretrained(base, tmp_path / "adapter")
    assert torch.allclose(_logits(reloaded), _logits(model), atol = 1e-5)


@pytest.mark.parametrize("rows", [GROWN, VOCAB - 8])
def test_merged_export_carries_the_resized_table(tmp_path, rows):
    model = _train_resized(tmp_path / "base", rows)
    merge_and_overwrite_lora(
        get_model_name = lambda name, **kwargs: name, model = model, tokenizer = None, save_directory = str(tmp_path / "merged"),
        push_to_hub = False, private = False, token = None, output_dtype = torch.float32, save_method = "merged_16bit",
    )
    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert (config["vocab_size"], config["vocab_size_per_layer_input"]) == (rows, rows)
    saved = load_file(tmp_path / "merged" / "model.safetensors")
    table = next(v for k, v in saved.items() if "embed_tokens_per_layer" in k)
    assert torch.equal(table, _table(model.get_base_model()))
    merged = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "merged", dtype = torch.float32)
    ids = IDS.clamp(max = rows - 1)
    assert torch.allclose(_logits(merged, ids), _logits(model, ids), atol = 1e-4)
