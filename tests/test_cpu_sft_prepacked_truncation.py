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

"""A dataset packed ahead of SFTTrainer (trl pack_dataset) and cut to a smaller max_length on CPU: the document
lengths must be cut with the tokens, or the collator builds position_ids for the uncut row."""

import dataclasses

import pytest
import torch


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 256,
                         tie_word_embeddings = False)
    return LlamaForCausalLM(config)


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3, **{f"t{i}": i for i in range(4, 64)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", unk_token = "<unk>",
                                   bos_token = "<s>", eos_token = "</s>")


def _modes():
    from trl import SFTConfig
    fields = {f.name for f in dataclasses.fields(SFTConfig)}
    return ["keep_start", "keep_end"] if "truncation_mode" in fields else ["keep_start"]


@pytest.mark.parametrize("pad_to_multiple_of", [None, 64])
@pytest.mark.parametrize("mode", ["keep_start", "keep_end"])
def test_prepacked_rows_cut_their_document_lengths(tmp_path, mode, pad_to_multiple_of):
    from datasets import Dataset
    from trl import SFTConfig
    from trl.data_utils import pack_dataset
    from trl.trainer import sft_trainer
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer
    if mode not in _modes():
        pytest.skip("TRL < 1.0 has no truncation_mode and always keeps the start")
    docs = [[2] + [4 + (i * 7 + j) % 60 for j in range(n - 2)] + [3] for i, n in enumerate((47, 33, 27, 19))]
    packed = pack_dataset(Dataset.from_dict({"input_ids": docs}), seq_length = 128, strategy = "bfd")
    assert list(packed[0]["seq_lengths"]) == [47, 33, 27, 19]
    cap = 72
    kwargs = {"truncation_mode": mode} if "truncation_mode" in {f.name for f in dataclasses.fields(SFTConfig)} else {}
    base = sft_trainer.SFTTrainer
    base = base.__mro__[1] if getattr(base, "_unsloth_cpu", False) else base
    trainer = _make_cpu_sft_trainer(base)(
        model = _tiny_llama(), processing_class = _tokenizer(), train_dataset = packed,
        args = SFTConfig(output_dir = str(tmp_path), max_length = cap, packing = False, report_to = [], use_cpu = True,
                         pad_to_multiple_of = pad_to_multiple_of, dataset_num_proc = None, **kwargs),
    )
    row = trainer.train_dataset[0]
    from unsloth_zoo.cpu.trainer import _trl_collator_truncates
    if _trl_collator_truncates():
        assert len(row["input_ids"]) == sum(row["seq_lengths"]) == 126
        width = -(-cap // pad_to_multiple_of) * pad_to_multiple_of if pad_to_multiple_of else cap
        assert trainer.data_collator([row])["input_ids"].shape[1] == width
        return
    cut = slice(-cap, None) if mode == "keep_end" else slice(None, cap)
    owners = [k for k, doc in enumerate(docs) for _ in doc][cut]
    expected = [owners.count(k) for k in sorted(set(owners))]
    assert len(row["input_ids"]) == cap
    assert list(row["seq_lengths"]) == expected, (row["seq_lengths"], expected)
    batch = trainer.data_collator([row])
    # TRL 0.22 returns position_ids only for padding-free batches.
    if "position_ids" in batch:
        starts = (batch["position_ids"][0][: cap] == 0).nonzero().flatten().tolist()
        assert starts == [sum(expected[:k]) for k in range(len(expected))], starts
    trainer.train_dataset = trainer.train_dataset.select([0])
    trainer.args.max_steps = 1
    assert torch.isfinite(torch.tensor(trainer.train().training_loss))


@pytest.mark.parametrize("pad_to_multiple_of", [None, 16])
@pytest.mark.parametrize("mode", _modes())
def test_prepacked_stream_without_column_names(tmp_path, mode, pad_to_multiple_of):
    from datasets import Dataset
    from trl import SFTConfig
    from trl.trainer import sft_trainer
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer, _trl_collator_truncates

    # Mapping an existing split to a stream of document packs loses the declared columns.
    rows = Dataset.from_dict({"input_ids": [list(range(4, 20))], "seq_lengths": [[7, 5, 4]]})
    stream = rows.to_iterable_dataset().map(lambda row: {"input_ids": row["input_ids"]})
    assert stream.column_names is None
    params = {"truncation_mode": mode} if "keep_end" in _modes() else {}
    args = SFTConfig(output_dir = str(tmp_path), max_length = 10, max_steps = 1, use_cpu = True,
                     packing = False, report_to = [], pad_to_multiple_of = pad_to_multiple_of, **params)
    trainer = _make_cpu_sft_trainer(sft_trainer.SFTTrainer)(
        model = _tiny_llama(), processing_class = _tokenizer(), train_dataset = stream, args = args,
    )
    row = next(iter(trainer.train_dataset))
    if _trl_collator_truncates():
        assert list(row["seq_lengths"]) == [7, 5, 4]
        return
    expected = [1, 5, 4] if mode == "keep_end" else [7, 3]
    assert list(row["seq_lengths"]) == expected
    batch = trainer.data_collator([row])
    if "position_ids" in batch:
        assert batch["position_ids"][0, :10].tolist() == [i for n in expected for i in range(n)]
        assert (batch["labels"][0, :10] == -100).nonzero().flatten().tolist() == [
            sum(expected[:i]) for i in range(len(expected))
        ]


def test_fitting_and_unpacked_rows_are_untouched(monkeypatch):
    from types import SimpleNamespace
    from datasets import Dataset
    from unsloth_zoo.cpu.trainer import _clip_packed_rows
    args = SimpleNamespace(max_length = 8, truncation_mode = "keep_start")
    rows = Dataset.from_dict({"input_ids": [[1, 2, 3], list(range(10))], "seq_lengths": [[2, 1], None]})
    assert _clip_packed_rows(rows, args, packing = False)["seq_lengths"] == [[2, 1], None]
    assert _clip_packed_rows(rows, args, packing = True) is rows
    plain = Dataset.from_dict({"input_ids": [list(range(10))]})
    assert _clip_packed_rows(plain, args, packing = False) is plain
    monkeypatch.setattr("unsloth_zoo.cpu.trainer._trl_collator_truncates", lambda: False)
    tensors = Dataset.from_dict({"input_ids": [list(range(10))], "seq_lengths": [[6, 4]]}).with_format("torch")
    assert _clip_packed_rows(tensors, args, packing = False)[0]["seq_lengths"].tolist() == [6, 2]
