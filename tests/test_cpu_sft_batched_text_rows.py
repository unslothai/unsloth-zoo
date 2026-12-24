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


"""CPU SFT text rows are tokenized in batches, with the ids, columns and errors of one call per row."""

import inspect
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
pytest.importorskip("trl")

ROWS = ["", " ", "a", "<s>", "</s>", "<s>a b", "<s><s>a", "a b</s>", "a</s>\n", "<s>a</s>", " <s>a", "a<|end|>\n", "z \u00e9 b"]


def _tokenizer(auto_eos = False, module = None):
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<|end|>": 3, "a": 4, "b": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    end = " </s>" if auto_eos else ""
    backend.post_processor = processors.TemplateProcessing(
        single = "<s> $A" + end, pair = "<s> $A $B" + end, special_tokens = [("<s>", 1), ("</s>", 2)])
    calls = []

    class Counting(PreTrainedTokenizerFast):
        def __call__(self, text, **kwargs):
            calls.append(text)
            return super().__call__(text, **kwargs)
    Counting.__module__ = module or PreTrainedTokenizerFast.__module__
    tokenizer = Counting(tokenizer_object = backend, unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>")
    tokenizer.add_special_tokens({"additional_special_tokens": [AddedToken("<|end|>", special = True)]})
    return tokenizer, calls


def _map(dataset, tokenizer):
    from unsloth_zoo.cpu.trainer import _tokenize_text_rows
    args = SimpleNamespace(dataset_text_field = "text", dataset_num_proc = None, max_length = None, dataset_kwargs = None)
    return _tokenize_text_rows(dataset, tokenizer, args, None)


def _by_row(texts, auto_eos):
    """What the row by row map gave: no second BOS, no EOS behind a trailing special token."""
    tokenizer, _ = _tokenizer(auto_eos)
    out = []
    for text in texts:
        special = not text.startswith("<s>")
        if not (auto_eos and special) and not text.rstrip().endswith(("<s>", "</s>", "<|end|>", "<unk>")):
            text += "</s>"
        out.append(tokenizer(text, add_special_tokens = special)["input_ids"])
    return out


@pytest.mark.parametrize("chars", [None, 8], ids = ["one_call", "split_calls"])
@pytest.mark.parametrize("auto_eos", [False, True])
def test_text_rows_are_tokenized_in_batches(monkeypatch, auto_eos, chars):
    from datasets import Dataset
    if chars is not None:
        monkeypatch.setattr("unsloth_zoo.cpu.trainer._TEXT_BATCH_CHARS", chars)
    texts = ROWS * 20
    tokenizer, calls = _tokenizer(auto_eos)
    out = _map(Dataset.from_dict({"id": list(range(len(texts))), "text": texts}), tokenizer)
    assert out.column_names == ["id", "text", "input_ids"]
    assert out["id"][:] == list(range(len(texts))) and out["text"][:] == texts
    assert out["input_ids"][:] == _by_row(texts, auto_eos)
    assert out.features["input_ids"].feature.dtype == "int32"
    if chars is None:
        assert len(calls) <= 5, len(calls)  # the probes and one call per add_special_tokens choice


def test_a_bad_row_raises_the_same_error():
    from datasets import Dataset
    tokenizer, _ = _tokenizer()
    with pytest.raises(AttributeError, match = "'NoneType' object has no attribute 'startswith'"):
        _map(Dataset.from_dict({"text": ["a", None, "b"]}), tokenizer)


@pytest.mark.parametrize("case", ["custom_tokenizer", "fill_token", "transform", "stream"])
def test_rows_that_may_not_batch_stay_row_by_row(case):
    from datasets import Dataset
    tokenizer, calls = _tokenizer(module = "transformers_modules.custom" if case == "custom_tokenizer" else None)
    dataset = Dataset.from_dict({"text": ROWS})
    if case == "fill_token":
        from transformers import CodeLlamaTokenizerFast
        assert "fill_token" in inspect.signature(CodeLlamaTokenizerFast.__init__).parameters
        tokenizer.fill_token = "<FILL_ME>"
    elif case == "transform":
        dataset = dataset.with_transform(lambda batch: {"text": list(batch["text"])})
    elif case == "stream":
        dataset = dataset.to_iterable_dataset()
    out = [row["input_ids"] for row in _map(dataset, tokenizer).with_format(None)]
    assert out == _by_row(ROWS, False)
    assert all(isinstance(text, str) for text in calls)
