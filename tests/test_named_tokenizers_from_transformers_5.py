# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A folder whose tokenizer Transformers 5 saved under a class of its own loads the same on both versions."""

import copy
import json
import pickle

import pytest

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from tokenizers import processors
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from unsloth_zoo import tokenizers_from_transformers_5 as module

WORDS = ["<unk>", "<s>", "</s>", "<pad>", "<image>", "<|start|>", "<mask>", "<think>", "hello", "world"]
CLASSES = ["GemmaTokenizer", "Qwen2Tokenizer", "LlamaTokenizer", "GPT2Tokenizer"]


@pytest.fixture(autouse=True)
def patched(monkeypatch):
    monkeypatch.setattr(PreTrainedTokenizerBase, "_from_pretrained", PreTrainedTokenizerBase.__dict__["_from_pretrained"])
    module.patch_named_tokenizers_from_transformers_5()


def _save(folder, name, around="$A", **config):
    backend = tokenizers.Tokenizer(tokenizers.models.BPE({w: i for i, w in enumerate(WORDS)}, [], unk_token="<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(WORDS[:7])
    backend.add_tokens(WORDS[7:])
    backend.post_processor = processors.Sequence([processors.TemplateProcessing(
        single=around, pair=f"{around} $B", special_tokens=[("<s>", 1), ("</s>", 2)],
    )])
    folder.mkdir()
    backend.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "backend": "tokenizers", "is_local": True, "local_files_only": True, "tokenizer_class": name,
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "model_max_length": 64,
        "extra_special_tokens": ["<|start|>"], "model_specific_special_tokens": {"image_token": "<image>"},
        **config,
    }))
    return str(folder)


def _check(tokenizer):
    assert len(tokenizer) == len(WORDS)
    assert (tokenizer.image_token, tokenizer.image_token_id) == ("<image>", 4)
    assert {"<|start|>", "<image>"} <= set(tokenizer.all_special_tokens)
    assert tokenizer.decode([5, 7, 8, 4, 9], skip_special_tokens=True).replace(" ", "") == "<think>helloworld"


@pytest.mark.parametrize("name", CLASSES)
def test_listed_and_named_tokens_stay_special(tmp_path, name):
    tokenizer = AutoTokenizer.from_pretrained(_save(tmp_path / "saved", name))
    _check(tokenizer)
    _check(pickle.loads(pickle.dumps(tokenizer)))
    _check(copy.deepcopy(tokenizer))
    tokenizer.save_pretrained(str(tmp_path / "again"))
    _check(AutoTokenizer.from_pretrained(str(tmp_path / "again")))


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("around, ids", [("$A", [8]), ("<s> $A", [1, 8]), ("$A </s>", [8, 2]), ("<s> $A </s>", [1, 8, 2])])
def test_a_bos_and_an_eos_are_added_only_when_tokenizer_json_says_so(tmp_path, name, around, ids):
    tokenizer = AutoTokenizer.from_pretrained(_save(tmp_path / "saved", name, around))
    assert tokenizer("hello")["input_ids"] == ids
    tokenizer.save_pretrained(str(tmp_path / "again"))
    assert AutoTokenizer.from_pretrained(str(tmp_path / "again"))("hello")["input_ids"] == ids


@pytest.mark.parametrize("around, ids", [("$A", [8]), ("<s> $A", [1, 8])])
def test_the_slow_class_adds_the_same_tokens(tmp_path, around, ids):
    folder = _save(tmp_path / "saved", "GPT2Tokenizer", around)
    (tmp_path / "saved" / "vocab.json").write_text(json.dumps({w: i for i, w in enumerate(WORDS)}))
    (tmp_path / "saved" / "merges.txt").write_text("#version: 0.2\n")
    assert AutoTokenizer.from_pretrained(folder, use_fast=False)("hello")["input_ids"] == ids


def test_what_the_caller_asks_for_wins(tmp_path):
    folder = _save(tmp_path / "saved", "LlamaTokenizer")
    assert AutoTokenizer.from_pretrained(folder, add_bos_token=True)("hello")["input_ids"] == [1, 8]


def test_files_of_transformers_4_and_a_second_patch_change_nothing(tmp_path, monkeypatch):
    patched = PreTrainedTokenizerBase.__dict__["_from_pretrained"]
    module.patch_named_tokenizers_from_transformers_5()
    assert PreTrainedTokenizerBase.__dict__["_from_pretrained"] is patched
    monkeypatch.setattr(module, "_name_special_tokens", lambda *args: pytest.fail("not a file of Transformers 5"))
    folder = tmp_path / "saved"
    _save(folder, "LlamaTokenizer")
    config = json.loads((folder / "tokenizer_config.json").read_text())
    for key in ("backend", "is_local", "local_files_only", "extra_special_tokens", "model_specific_special_tokens"):
        del config[key]
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    AutoTokenizer.from_pretrained(str(folder))


@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("words", [1, 50000])
def test_the_post_processor_is_found_anywhere_in_the_file(tmp_path, indent, words):
    path = tmp_path / "tokenizer.json"
    around = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>"}}, {"Sequence": {"id": "A"}}]}
    for value, expected in (
        (around, (["<s>"], [])),
        ({"type": "Sequence", "processors": [{"type": "ByteLevel"}, around]}, (["<s>"], [])),
        ({"type": "Sequence", "processors": [{"type": "ByteLevel"}]}, ([], [])),
        ({"type": "Sequence", "processors": [around, {"type": "TemplateProcessing", "single": [
            {"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "</s>"}}]}]}, (["<s>"], ["</s>"])),
        ({"type": "Other", "words": ["long"] * words}, None),
        (None, ([], [])),
    ):
        data = {"added_tokens": ['"post_processor": 1'] * words, "post_processor": value, "model": {}}
        path.write_text(json.dumps(data, indent=indent))
        assert module._added_around_text(path) == expected
    path.write_text("{}")
    assert module._added_around_text(path) == ([], [])


def test_every_path_installs_it(monkeypatch):
    import importlib

    from unsloth_zoo.temporary_patches import TEMPORARY_PATCHES

    assert module.patch_named_tokenizers_from_transformers_5 in TEMPORARY_PATCHES
    cpu = importlib.import_module("unsloth_zoo.cpu")
    current = PreTrainedTokenizerBase.__dict__["_from_pretrained"].__func__
    monkeypatch.setattr(PreTrainedTokenizerBase, "_from_pretrained", classmethod(getattr(current, "_unsloth_original", current)))
    importlib.reload(cpu)
    installed = hasattr(PreTrainedTokenizerBase.__dict__["_from_pretrained"].__func__, "_unsloth_original")
    assert installed is (int(transformers.__version__.split(".")[0]) < 5)
