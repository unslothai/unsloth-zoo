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

"""Gemma 4 instruct adds no BOS to plain text while GGUF runtimes always do: one warning, only for that case."""

import types

import pytest
from datasets import Dataset

from unsloth_zoo.dataset_utils import sft_prepare_dataset

TURNS = "{% for m in messages %}<|turn>{{ m['role'] }} {{ m['content'] }}<eos>{% endfor %}"
TEXT = ["w1 w2", "w3 w4"]
CHAT = [[{"role": "user", "content": "w1"}, {"role": "assistant", "content": "w2"}]] * 2


def _tokenizer(adds_bos = False, template = "{{ bos_token }}" + TURNS):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    words = ["<unk>", "<bos>", "<eos>", "<|turn>", "user", "assistant", "a"] + [f"w{i}" for i in range(9)]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token = "<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if adds_bos: t.post_processor = processors.TemplateProcessing(single = "<bos> $A", special_tokens = [("<bos>", 1)])
    t = PreTrainedTokenizerFast(tokenizer_object = t, unk_token = "<unk>", bos_token = "<bos>", eos_token = "<eos>", pad_token = "<eos>")
    t.chat_template = template
    return t


def _gpu(data, tokenizer, func, name):
    args = types.SimpleNamespace(max_length = 64, dataset_text_field = "text", dataset_num_proc = 1, packing_strategy = "bfd")
    trainer = types.SimpleNamespace(model = None, data_collator = None)
    return sft_prepare_dataset(trainer, Dataset.from_dict(data), tokenizer, args, False, func, name)


def _cpu(data, tokenizer, func, name):
    from unsloth_zoo.cpu.trainer import _warn_first_text_without_bos
    if func is not None: func = lambda row: row["x"]  # row by row there
    _warn_first_text_without_bos(Dataset.from_dict(data), tokenizer, types.SimpleNamespace(dataset_text_field = "text"), func, name)


CASES = {
    "text": (dict(data = {"text": TEXT}), True),
    "formatting_func": (dict(data = {"x": TEXT}, func = lambda batch: list(batch["x"])), True),
    "prompt completion": (dict(data = {"prompt": TEXT, "completion": ["w5", "w6"]}), True),
    "eval": (dict(data = {"text": TEXT}, name = "eval"), False),
    "rows with bos": (dict(data = {"text": ["<bos>" + " " + x for x in TEXT]}), False),
    "messages": (dict(data = {"messages": CHAT}), False),
    "tokenizer adds bos": (dict(data = {"text": TEXT}, tokenizer = _tokenizer(adds_bos = True)), False),
    "template without bos": (dict(data = {"text": TEXT}, tokenizer = _tokenizer(template = TURNS)), False),
    "other family": (dict(data = {"text": TEXT}, tokenizer = _tokenizer(template = "{{ bos_token }}" + TURNS.replace("<|turn>", ""))), False),
}


@pytest.mark.parametrize("route", [_gpu, _cpu], ids = ["gpu", "cpu"])
@pytest.mark.parametrize("case", CASES)
def test_warns_only_for_plain_gemma4_text(route, case, capsys):
    kwargs, expected = CASES[case]
    route(kwargs["data"], kwargs.get("tokenizer") or _tokenizer(), kwargs.get("func"), kwargs.get("name", "train"))
    assert capsys.readouterr().out.count("plain-text rows have no <bos>") == int(expected)


def test_cpu_sharegpt_rows_get_the_template_not_the_formatted_text(capsys):
    turns = [[{"from": "human", "value": "w1"}, {"from": "gpt", "value": "w2"}]] * 2
    _cpu({"conversations": turns, "x": TEXT}, _tokenizer(), lambda batch: batch["x"], "train")
    assert "plain-text rows have no" not in capsys.readouterr().out
    _cpu({"conversations": turns, "text": TEXT}, _tokenizer(), None, "train")  # text wins without a formatting_func
    assert "plain-text rows have no" in capsys.readouterr().out
