# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Double-BOS detection in sft_prepare_dataset; Llama-3 has no literal BOS, so arm A (row[field][0],
one char) was the only live arm; tests read tokenized output (forked children hide state)."""

import pytest
from datasets import Dataset

from unsloth_zoo.dataset_utils import sft_prepare_dataset


BOS = "<|begin_of_text|>"
BOS_ID = 128000
CONTENT_IDS = [10, 11, 12]

# BOS via a Jinja variable, so the literal is absent and arm B cannot fire.
JINJA_BOS_TEMPLATE = "{{- bos_token }}\n{%- for m in messages %}{{ m['content'] }}{%- endfor %}"
# Carries the literal, which arm B is supposed to catch.
LITERAL_BOS_TEMPLATE = "{{ '" + BOS + "' }}{{ messages }}"


class BosStubTokenizer:
    """Encodes add_special_tokens into the output: one leading BOS id if the text starts with BOS, another if specials are requested; correct gives one, the bug two."""

    def __init__(self, bos_token=BOS, chat_template=JINJA_BOS_TEMPLATE):
        self.bos_token = bos_token
        self.chat_template = chat_template

    def __call__(
        self,
        texts,
        truncation=True,
        max_length=None,
        return_token_type_ids=False,
        add_special_tokens=True,
    ):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for text in texts:
            # list-valued column arrives as a list of lists under batched=True
            if isinstance(text, (list, tuple)):
                text = text[0] if len(text) != 0 else ""
            ids = list(CONTENT_IDS)
            if self.bos_token is not None and text.startswith(self.bos_token):
                ids = [BOS_ID] + ids
            if self.bos_token is not None and add_special_tokens:
                ids = [BOS_ID] + ids
            rows.append(ids)
        return {"input_ids": rows}


class Args:
    def __init__(self, dataset_text_field="text"):
        self.max_length = 64
        self.dataset_text_field = dataset_text_field
        self.remove_unused_columns = True


class DummyTrainer:
    """Stands in for SFTTrainer: only .model is read and .data_collator is set."""

    def __init__(self):
        self.model = None
        self.data_collator = None


def _prepare(dataset, tokenizer, dataset_text_field="text"):
    prepared = sft_prepare_dataset(
        DummyTrainer(),
        dataset,
        tokenizer,
        Args(dataset_text_field),
        packing=False,
        formatting_func=None,
        dataset_name="train",
    )
    rows = [list(row["input_ids"]) for row in prepared]
    assert rows, "sft_prepare_dataset returned no rows"
    return rows


def _leading_bos_count(ids):
    count = 0
    for token in ids:
        if token != BOS_ID:
            break
        count += 1
    return count


def test_text_already_starting_with_bos_is_not_double_bos():
    """Unpatched, arm A never fires and every row gets two BOS ids."""
    dataset = Dataset.from_dict({"text": [BOS + "hello world", BOS + "second row"]})

    rows = _prepare(dataset, BosStubTokenizer())

    for ids in rows:
        assert _leading_bos_count(ids) == 1, (
            f"expected exactly one leading BOS id, got {_leading_bos_count(ids)} "
            f"in {ids} - a second {BOS!r} was prepended to text that already had one"
        )


def test_text_without_bos_still_gets_exactly_one():
    """The other direction: text with no BOS must still get one."""
    dataset = Dataset.from_dict({"text": ["hello world", "second row"]})

    rows = _prepare(dataset, BosStubTokenizer())

    for ids in rows:
        assert _leading_bos_count(ids) == 1, (
            f"expected exactly one leading BOS id, got {_leading_bos_count(ids)} in {ids}"
        )


def test_literal_bos_in_chat_template_still_detected():
    """Tests arm B alone: the text carries no BOS so arm A cannot fire; with BOS in the text the test would pass even if arm B were deleted."""
    dataset = Dataset.from_dict({"text": ["hello world", "second row"]})

    rows = _prepare(dataset, BosStubTokenizer(chat_template=LITERAL_BOS_TEMPLATE))

    for ids in rows:
        assert _leading_bos_count(ids) == 0, (
            f"literal BOS in the chat template no longer suppresses the extra BOS: {ids}"
        )


def test_list_valued_text_field_is_unwrapped():
    """A list-valued field: element 0 really is the text, so unwrapping is correct."""
    dataset = Dataset.from_dict({"text": [[BOS + "hello world"], [BOS + "second row"]]})

    rows = _prepare(dataset, BosStubTokenizer())

    for ids in rows:
        assert _leading_bos_count(ids) == 1, (
            f"double BOS not detected for a list-valued text field: {ids}"
        )


def test_no_bos_token_on_tokenizer_is_a_noop():
    """No bos_token (Qwen2.5): must not crash, no BOS id may appear."""
    dataset = Dataset.from_dict({"text": ["hello world", "second row"]})

    rows = _prepare(dataset, BosStubTokenizer(bos_token=None, chat_template="{{ messages }}"))

    for ids in rows:
        assert _leading_bos_count(ids) == 0, ids
        assert ids == CONTENT_IDS, ids


def _one_bos_tokenizer(auto_eos = False):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    vocab = {"<s>": 0, "</s>": 1, "<unk>": 2, "hi": 3, "there": 4, "you": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single = "<s> $A </s>" if auto_eos else "<s> $A", special_tokens = [("<s>", 0), ("</s>", 1)],
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, bos_token = "<s>", eos_token = "</s>", unk_token = "<unk>")
    tokenizer.chat_template = JINJA_BOS_TEMPLATE
    return tokenizer


def _mixed(rows, layout, tokenizer, **args):
    """rows: (prompt, completion) pairs, through the text column, formatting_func or prompt / completion."""
    settings = Args()
    for key, value in args.items(): setattr(settings, key, value)
    trainer, formatting_func = DummyTrainer(), None
    if layout == "prompt_completion":
        trainer.completion_only_loss = True
        data = {"prompt": [a for a, _ in rows], "completion": [b for _, b in rows]}
    else:
        data = {"text" if layout == "text" else "raw": [a + b for a, b in rows]}
        if layout == "formatting_func": formatting_func = lambda x: x["raw"] if isinstance(x["raw"], list) else [x["raw"]]
    out = sft_prepare_dataset(trainer, Dataset.from_dict(data), tokenizer, settings, packing = False,
                              formatting_func = formatting_func, dataset_name = "train")
    return [{k: list(v) for k, v in row.items()} for row in out]


PLAIN, RENDERED, TWICE = ("hi ", "there"), ("<s> hi ", "you"), ("<s><s> hi ", "you")


# A prompt / completion row gets its EOS from the completion, so auto_eos applies to the other two layouts only.
@pytest.mark.parametrize("layout, auto_eos", [("text", False), ("text", True), ("formatting_func", False),
                                              ("formatting_func", True), ("prompt_completion", False)])
@pytest.mark.parametrize("order", [(PLAIN, RENDERED, PLAIN, TWICE), (RENDERED, PLAIN, TWICE, PLAIN)], ids = ["plain_first", "rendered_first"])
def test_mixed_rows_get_one_bos_each(order, layout, auto_eos):
    rows = _mixed(order, layout, _one_bos_tokenizer(auto_eos))
    ids = {PLAIN: [0, 3, 4, 1], RENDERED: [0, 3, 5, 1], TWICE: [0, 0, 3, 5, 1]}
    assert [row["input_ids"] for row in rows] == [ids[x] for x in order]
    if layout == "prompt_completion":
        # Some TRL versions get labels built from the mask.
        masks = [row.get("completion_mask") or [int(x != -100) for x in row["labels"]] for row in rows]
        assert masks == [[0] * (len(ids[x]) - 2) + [1, 1] for x in order]
    else:
        assert [row["attention_mask"] for row in rows] == [[1] * len(ids[x]) for x in order]


@pytest.mark.parametrize("mode", ["keep_start", "keep_end"])
def test_mixed_rows_are_truncated_like_single_kind_rows(mode):
    args = dict(max_length = 3, truncation_mode = mode)
    mixed = _mixed((RENDERED, PLAIN), "text", _one_bos_tokenizer(), **args)
    assert mixed == _mixed((RENDERED,), "text", _one_bos_tokenizer(), **args) + _mixed((PLAIN,), "text", _one_bos_tokenizer(), **args)


@pytest.mark.parametrize("texts, special", [(["hi", "you"], True), (["<s> hi", "<s> you"], False), ("hi", True), ("<s> hi", False)])
def test_rows_of_one_kind_take_one_tokenizer_call(texts, special):
    from unsloth_zoo.dataset_utils import _tokenize_one_bos
    calls = []
    out = _tokenize_one_bos(lambda x, **kw: calls.append((x, kw)) or "out", texts, "<s>", True, truncation = True)
    assert out == "out" and calls == [(texts, {"truncation": True, "add_special_tokens": special})]
