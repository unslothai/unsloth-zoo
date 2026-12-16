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

"""A notebook's LoRA cell after a full_finetuning = True load: the GPU loaders return the model unchanged, so every
weight keeps training. The CPU loader used to wrap it in LoRA and freeze the base weights."""

import pytest
import torch

pytest.importorskip("peft")


def _save_tiny(path, tied = False):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                                 num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 64,
                                 tie_word_embeddings = tied)).save_pretrained(str(path))


def _save_tokenizer(path, words = "a b c d e f"):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {"[UNK]": 0, "[PAD]": 1, "</s>": 2, **{w: i + 3 for i, w in enumerate(words.split())}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token = "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = tokenizer, unk_token = "[UNK]", pad_token = "[PAD]",
                            eos_token = "</s>").save_pretrained(str(path))


def _load(tmp_path, full):
    from unsloth_zoo.cpu.loader import FastCPUModel
    _save_tiny(tmp_path)
    _save_tokenizer(tmp_path)
    model, _ = FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = False, max_seq_length = 64,
                                            full_finetuning = full)
    return model


def test_get_peft_model_keeps_full_finetuning(tmp_path):
    from peft import PeftModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _load(tmp_path, True)
    total = sum(p.numel() for p in model.parameters())
    out = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
    trainable = sum(p.numel() for p in out.parameters() if p.requires_grad)
    assert not isinstance(out, PeftModel) and out is model, f"full finetuning became {type(out).__name__}"
    assert trainable == total, f"{trainable} of {total} parameters train after get_peft_model"
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    before = out.model.layers[0].mlp.down_proj.weight.detach().clone()
    torch.optim.SGD(out.parameters(), lr = 1.0).zero_grad()
    out(input_ids = ids, labels = ids).loss.backward()
    with torch.no_grad():
        for p in out.parameters():
            p -= p.grad
    moved = (out.model.layers[0].mlp.down_proj.weight - before).abs().max().item()
    assert moved > 0, f"a non-LoRA weight moved by {moved}"


def test_lora_load_still_gets_adapters(tmp_path):
    from peft import PeftModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _load(tmp_path, False)
    out = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
    names = [n for n, p in out.named_parameters() if p.requires_grad]
    assert isinstance(out, PeftModel) and names and all("lora_" in n for n in names), names


def test_reloaded_adapter_is_not_full_finetuning(tmp_path):
    from peft import PeftModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    lora = FastCPUModel.get_peft_model(_load(tmp_path / "base", False), r = 4, target_modules = ["q_proj", "v_proj"])
    lora.save_pretrained(str(tmp_path / "adapter"))
    _save_tokenizer(tmp_path / "adapter")
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "adapter"), load_in_4bit = False, max_seq_length = 64,
                                            full_finetuning = True)
    assert isinstance(model, PeftModel) and model._unsloth_full_finetuning is False
