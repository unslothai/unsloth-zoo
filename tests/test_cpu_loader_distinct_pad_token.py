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

"""The CPU loader picks a pad token as the GPU route's patch_tokenizer does: a reserved pad already in the vocab
instead of the EOS, so an id-based LM collator keeps the real EOS targets."""

import pytest
import torch

VOCAB = ["<unk>", "<s>", "</s>", "<|finetune_right_pad_id|>"] + [f"w{i}" for i in range(60)]


def _checkpoint(tmp_path, pad_is_eos):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    backend = Tokenizer(models.WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, bos_token = "<s>", eos_token = "</s>",
                                        unk_token = "<unk>", pad_token = "</s>" if pad_is_eos else None)
    config = LlamaConfig(vocab_size = len(VOCAB), hidden_size = 32, intermediate_size = 64, num_attention_heads = 4,
                         num_key_value_heads = 2, num_hidden_layers = 1, max_position_embeddings = 64,
                         bos_token_id = 1, eos_token_id = 2, pad_token_id = None)
    torch.manual_seed(0)
    path = tmp_path / ("alias" if pad_is_eos else "missing")
    LlamaForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("pad_is_eos", [False, True])
@pytest.mark.parametrize("full_finetuning", [False, True])
def test_reserved_pad_keeps_eos_labels(tmp_path, pad_is_eos, full_finetuning):
    from transformers import DataCollatorForLanguageModeling
    from unsloth_zoo.cpu.loader import FastCPUModel
    model, tokenizer = FastCPUModel.from_pretrained(
        _checkpoint(tmp_path, pad_is_eos), load_in_4bit = False, dtype = torch.float32,
        full_finetuning = full_finetuning, use_gradient_checkpointing = False,
    )
    assert tokenizer.pad_token in ("<|finetune_right_pad_id|>", "<unk>")
    assert tokenizer.pad_token_id != tokenizer.eos_token_id
    assert model.get_input_embeddings().weight.shape[0] == len(VOCAB)
    assert model.config.pad_token_id == tokenizer.pad_token_id
    rows = [tokenizer("w1 w2 w3 </s>")["input_ids"], tokenizer("w4 </s>")["input_ids"]]
    batch = DataCollatorForLanguageModeling(tokenizer = tokenizer, mlm = False)([{"input_ids": r} for r in rows])
    expected = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
    assert torch.equal(batch["labels"], expected)
    assert int((batch["labels"] == tokenizer.eos_token_id).sum()) == 2


def test_no_spare_token_still_pads_with_eos(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from unsloth_zoo.cpu.loader import FastCPUModel
    vocab = ["<s>", "</s>"] + [f"w{i}" for i in range(30)]
    backend = Tokenizer(models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token = "w0"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, bos_token = "<s>", eos_token = "</s>")
    config = LlamaConfig(vocab_size = len(vocab), hidden_size = 32, intermediate_size = 64, num_attention_heads = 4,
                         num_key_value_heads = 2, num_hidden_layers = 1, max_position_embeddings = 64,
                         bos_token_id = 0, eos_token_id = 1, pad_token_id = None)
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    model, tokenizer = FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = False, dtype = torch.float32)
    assert tokenizer.pad_token == "</s>"
    assert model.get_input_embeddings().weight.shape[0] == len(vocab)


def test_adapter_pad_past_the_base_vocab_survives_reopen(tmp_path):
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from unsloth_zoo.cpu.loader import FastCPUModel
    vocab = ["<unk>", "<s>", "</s>"] + [f"w{i}" for i in range(29)]
    backend = Tokenizer(models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, bos_token = "<s>", eos_token = "</s>",
                                        unk_token = "<unk>")
    config = LlamaConfig(vocab_size = len(vocab), hidden_size = 32, intermediate_size = 64, num_attention_heads = 4,
                         num_key_value_heads = 2, num_hidden_layers = 1, max_position_embeddings = 64,
                         bos_token_id = 1, eos_token_id = 2, pad_token_id = None)
    torch.manual_seed(0)
    base = tmp_path / "base"
    LlamaForCausalLM(config).save_pretrained(base)
    tokenizer.save_pretrained(base)
    # An adapter trained elsewhere with its own new pad row past the base vocabulary.
    model, tokenizer = FastCPUModel.from_pretrained(str(base), load_in_4bit = False, dtype = torch.float32,
                                                    use_gradient_checkpointing = False)
    tokenizer.add_special_tokens({"pad_token": "<|PAD_TOKEN|>"})
    model.resize_token_embeddings(len(tokenizer))
    model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj"],
                                        modules_to_save = ["embed_tokens", "lm_head"])
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    saved_pad = AutoTokenizer.from_pretrained(adapter).pad_token_id
    assert saved_pad == len(vocab)

    model, tokenizer = FastCPUModel.from_pretrained(str(adapter), load_in_4bit = False, dtype = torch.float32,
                                                    use_gradient_checkpointing = False)
    assert tokenizer.pad_token == "<|PAD_TOKEN|>" and tokenizer.pad_token_id == saved_pad
    assert model.get_input_embeddings().weight.shape[0] == len(vocab) + 1
