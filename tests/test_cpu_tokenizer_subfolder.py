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

"""from_pretrained(repo, subfolder = "checkpoint-200", tokenizer_name = other): the subfolder belongs to the model's
weights. The GPU loaders read a separate tokenizer_name from its own root; the CPU loader used to look inside
other/checkpoint-200 and fail."""

import pytest

pytest.importorskip("tokenizers")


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


def test_separate_tokenizer_is_read_from_its_root(tmp_path):
    from unsloth_zoo.cpu.loader import FastCPUModel
    _save_tiny(tmp_path / "repo" / "checkpoint-200")
    _save_tokenizer(tmp_path / "tok")
    model, tokenizer = FastCPUModel.from_pretrained(str(tmp_path / "repo"), subfolder = "checkpoint-200",
                                                    tokenizer_name = str(tmp_path / "tok"), load_in_4bit = False,
                                                    max_seq_length = 64)
    ids = tokenizer("a b c")["input_ids"]
    assert ids[:3] == [3, 4, 5], ids
    assert model.config.vocab_size == 64


def test_same_repo_tokenizer_keeps_the_subfolder(tmp_path):
    from unsloth_zoo.cpu.loader import FastCPUModel
    _save_tiny(tmp_path / "repo" / "checkpoint-200")
    # Different words in the subfolder than at the root: the subfolder's tokenizer must win, as before.
    _save_tokenizer(tmp_path / "repo" / "checkpoint-200", words = "c b a d e f")
    _save_tokenizer(tmp_path / "repo")
    model, tokenizer = FastCPUModel.from_pretrained(str(tmp_path / "repo"), subfolder = "checkpoint-200",
                                                    load_in_4bit = False, max_seq_length = 64)
    ids = tokenizer("a b c")["input_ids"]
    assert ids[:3] == [5, 4, 3], ids
    # The same lookup applies to SentencePiece assets recovered at export.
    (tmp_path / "repo" / "tokenizer.model").write_bytes(b"root")
    (tmp_path / "repo" / "checkpoint-200" / "tokenizer.model").write_bytes(b"checkpoint")
    model.save_pretrained_merged(str(tmp_path / "merged"), tokenizer)
    assert (tmp_path / "merged" / "tokenizer.model").read_bytes() == b"checkpoint"


def test_prequantized_redirect_keeps_the_subfolder(tmp_path):
    # No tokenizer_name: load_in_4bit = False redirects m-bnb-4bit to m, the tokenizer still comes from m-bnb-4bit/ck.
    from unsloth_zoo.cpu.loader import FastCPUModel
    _save_tiny(tmp_path / "m" / "ck")
    _save_tiny(tmp_path / "m-bnb-4bit" / "ck")
    _save_tokenizer(tmp_path / "m-bnb-4bit" / "ck", words = "c b a d e f")
    _, tokenizer = FastCPUModel.from_pretrained(str(tmp_path / "m-bnb-4bit"), subfolder = "ck",
                                                load_in_4bit = False, max_seq_length = 64)
    ids = tokenizer("a b c")["input_ids"]
    assert ids[:3] == [5, 4, 3], ids
