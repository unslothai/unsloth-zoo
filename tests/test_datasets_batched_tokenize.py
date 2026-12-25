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

"""Preference data tokenized a batch at a time equals TRL's own row by row result, column by column."""

import importlib
import inspect
import json
import random

import pytest
import torch
from PIL import Image
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Qwen2ForSequenceClassification
from transformers import Qwen2ForTokenClassification

from unsloth_zoo.temporary_patches import datasets_batched_tokenize as batched
from unsloth_zoo.temporary_patches.datasets_batched_tokenize import patch_datasets_map_batched_tokenize

trl = pytest.importorskip("trl")

# TRL 1.x: one tokenize_fn per trainer.
MODERN = hasattr(trl.KTOTrainer, "_prepare_dataset")
WORDS = "table image answer item picture several one each turn show explain in with the a of".split()
CHAT = (
    "{% if tools %}<|im_start|>tools {{ tools | tojson }}<|im_end|>\n{% endif %}"
    "{% for m in messages %}{% if m['role'] == 'bad' %}{{ raise_exception('unknown role') }}{% endif %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] | trim }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% if thinking %}<think>{% endif %}{% endif %}"
)


def _tokenizer(bos):
    engine = Tokenizer(models.BPE())
    engine.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    special = ["<pad>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>"]
    engine.train_from_iterator(WORDS * 3 + ["user assistant tools"], trainers.BpeTrainer(
        vocab_size = 400, special_tokens = special, initial_alphabet = pre_tokenizers.ByteLevel.alphabet()))
    if bos:
        engine.post_processor = processors.TemplateProcessing(single = "<s> $A", special_tokens = [("<s>", 1)])
    out = PreTrainedTokenizerFast(
        tokenizer_object = engine, bos_token = "<s>", eos_token = "</s>", pad_token = "<pad>")
    out.chat_template = CHAT
    return out


def _say(rng, low = 1, high = 12):
    return " ".join(rng.choices(WORDS, k = rng.randint(low, high)))


def _rows(chat, n = 45, tools = True):
    rng, rows = random.Random(0), []
    for i in range(n):
        if chat:
            turn = lambda role: [{"role": role, "content": _say(rng)}]
            row = dict(prompt = turn("user") + (turn("assistant") + turn("user") if i % 3 else []),
                       chosen = turn("assistant"), rejected = turn("assistant"))
            if tools: row["tools"] = json.dumps([{"name": "f", "parameters": {"x": i}}]) if i % 4 == 0 else None
        else:
            row = dict(prompt = _say(rng), chosen = " " + _say(rng), rejected = " " + _say(rng))
        rows.append(row)
    return Dataset.from_list(rows)


def _model(cls, tokenizer):
    torch.manual_seed(0)
    return cls(Qwen2Config(vocab_size = len(tokenizer), hidden_size = 8, intermediate_size = 8, num_hidden_layers = 1,
                           num_attention_heads = 2, num_key_value_heads = 2, num_labels = 1, pad_token_id = 0))


def _class(name):
    for module in ("trl", f"trl.experimental.{name.lower()}"):
        try:
            module = importlib.import_module(module)
            return getattr(module, name + "Trainer"), getattr(module, name + "Config")
        except (ImportError, AttributeError):
            continue
    pytest.skip(f"this TRL has no {name}Trainer")


def _behind_a_transform(name):
    """TRL puts a transform on reward (0.24 to 0.29) and DPO (0.29) data: the patch leaves such data alone."""
    return not MODERN and "with_transform(" in inspect.getsource(_class(name)[0])


def _limits(config, **limits):
    """TRL 0.29 has neither a prompt nor a completion limit any more."""
    return {k: v for k, v in limits.items() if k in config.__dataclass_fields__}


def _prepare(name, dataset, tokenizer, **config_kwargs):
    trainer, config = _class(name)
    limits = {"max_length": 256, **(_limits(config, max_prompt_length = 64) if name == "CPO" else {}), **config_kwargs}
    args = config(output_dir = "unused", report_to = [], use_cpu = True, bf16 = False, fp16 = False,
                  per_device_train_batch_size = 4, **limits)
    cls = {"Reward": Qwen2ForSequenceClassification, "PRM": Qwen2ForTokenClassification}.get(name, Qwen2ForCausalLM)
    extra = {"ref_model": _model(cls, tokenizer)} if name in ("DPO", "KTO") else {}
    return trainer(model = _model(cls, tokenizer), processing_class = tokenizer, train_dataset = dataset, args = args,
                   **extra).train_dataset


@pytest.fixture
def together(monkeypatch):
    """How many rows went through the batched form; the patch is on while the list is not None."""
    done, inner = [], batched._TokenizeBatch._together

    def spy(self, rows, *args):
        out = inner(self, rows, *args)
        done.append(len(rows))
        return out

    monkeypatch.setattr(batched._TokenizeBatch, "_together", spy)
    monkeypatch.setattr(Dataset, "map", Dataset.map)
    patch_datasets_map_batched_tokenize()
    return done


def _row_by_row(monkeypatch, *args, **kwargs):
    with monkeypatch.context() as m:
        m.setattr(batched, "_batched_form", lambda function, kwargs: None)
        return _prepare(*args, **kwargs)


def _same(got, expected):
    assert got.features == expected.features
    for column in expected.column_names:
        assert got[column][:] == expected[column][:], column


@pytest.mark.parametrize("bos", [False, True])
@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("name", ["DPO", "KTO", "Reward", "ORPO", "CPO"])
def test_equal_to_row_by_row(name, chat, bos, together, monkeypatch):
    tokenizer = _tokenizer(bos)
    # 0.2x cannot unpair more columns for KTO, and its reward trainer reads tools as JSON only from 0.29 on.
    tools = {"DPO": True, "KTO": MODERN, "Reward": "json.loads(" in inspect.getsource(_class("Reward")[0])}
    rows = _rows(chat, tools = tools.get(name, False))
    if name == "Reward" and not MODERN and not chat:
        rows = rows.remove_columns("prompt")
    expected = _row_by_row(monkeypatch, name, rows, tokenizer)
    assert not together
    _same(_prepare(name, rows, tokenizer), expected)
    if _behind_a_transform(name):
        assert not together
    elif name != "KTO" or MODERN:  # TRL 0.2x hands the tokenizer whole batches of KTO rows itself
        assert sum(together) == (90 if name == "KTO" else 45)


def test_truncated_rows_are_equal(together, monkeypatch):
    limits = _limits(_class("DPO")[1], max_prompt_length = 8, max_completion_length = 6)
    expected = _row_by_row(monkeypatch, "DPO", _rows(True), _tokenizer(True), max_length = 24, **limits)
    _same(_prepare("DPO", _rows(True), _tokenizer(True), max_length = 24, **limits), expected)
    assert bool(together) is not _behind_a_transform("DPO")


def test_stepwise_rows_are_equal(together, monkeypatch):
    rng = random.Random(0)
    rows = Dataset.from_list([
        dict(prompt = _say(rng), completions = [_say(rng) for _ in range(k)], labels = [i % 2 == 0] * k)
        for i in range(45) for k in [rng.randint(1, 4)]
    ])
    expected = _row_by_row(monkeypatch, "PRM", rows, _tokenizer(True))
    _same(_prepare("PRM", rows, _tokenizer(True)), expected)
    assert sum(together) == 45


def test_template_settings_of_each_row_are_used(together, monkeypatch):
    if not MODERN:
        pytest.skip("chat_template_kwargs is a column of TRL 1.x")
    rows = _rows(True).to_list()
    for i, row in enumerate(rows):
        row["chat_template_kwargs"] = {"thinking": i % 2 == 0}
    expected = _row_by_row(monkeypatch, "DPO", Dataset.from_list(rows), _tokenizer(False))
    _same(_prepare("DPO", Dataset.from_list(rows), _tokenizer(False)), expected)
    assert sum(together) == 45


@pytest.mark.parametrize("column", ["image", "images"])
def test_rows_with_pictures_are_left_alone(column, together):
    picture = Image.new("RGB", (4, 4))
    rows = Dataset.from_list([{"prompt": "a", column: picture if column == "image" else [picture]}] * 3)
    assert batched._has_media(rows) and not batched._has_media(_rows(True))


def test_another_tokenizer_goes_row_by_row(together, monkeypatch):
    class Odd(PreTrainedTokenizerFast):
        """Its batch call differs from its single call."""

        def __call__(self, text = None, **kwargs):
            out = super().__call__(text, **kwargs)
            if isinstance(text, list):
                out["input_ids"] = [ids + [3] for ids in out["input_ids"]]
            return out

    base = _tokenizer(True)
    tokenizer = Odd(tokenizer_object = base._tokenizer, bos_token = "<s>", eos_token = "</s>", pad_token = "<pad>")
    tokenizer.chat_template = CHAT
    expected = _row_by_row(monkeypatch, "DPO", _rows(True), tokenizer)
    assert _prepare("DPO", _rows(True), tokenizer).to_dict() == expected.to_dict()
    # Tried once, found different, not used.
    assert together == ([] if _behind_a_transform("DPO") else [45])


def test_an_error_keeps_its_own_message(together):
    rows = _rows(True).to_list()
    rows[30]["prompt"][0]["role"] = "bad"
    with pytest.raises(Exception, match = "role"):
        _prepare("DPO", Dataset.from_list(rows), _tokenizer(False))
    assert not together


def test_user_maps_are_left_alone(together, monkeypatch):
    monkeypatch.setattr(batched, "_TokenizeBatch", None)

    def tokenize_fn(row, processing_class):
        return {"n": len(processing_class(row["prompt"])["input_ids"])}

    out = _rows(False).map(tokenize_fn, fn_kwargs = {"processing_class": _tokenizer(False)})
    assert len(out["n"]) == 45
    assert patch_datasets_map_batched_tokenize() is None  # already there
