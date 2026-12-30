# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A folder whose tokenizer Transformers 5 saved as `TokenizersBackend` loads the same on both versions."""

import copy
import json
import pickle

import pytest

pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.auto import tokenization_auto

from unsloth_zoo.tokenizers_from_transformers_5 import patch_tokenizers_backend_class

WORDS = ["<|begin|>", "<|eot|>", "<|image|>", "<think>", "hello", "world"]


@pytest.fixture(autouse=True)
def patched(monkeypatch):
    monkeypatch.setattr(tokenization_auto, "tokenizer_class_from_name", tokenization_auto.tokenizer_class_from_name)
    patch_tokenizers_backend_class()


@pytest.fixture(params=["llama", "qwen3", "mistral"])
def folder(request, tmp_path):
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="hello"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    backend.add_special_tokens(WORDS[:3])
    backend.add_tokens(["<think>"])
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": request.param, "vocab_size": len(WORDS)}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "backend": "tokenizers", "tokenizer_class": "TokenizersBackend", "model_max_length": 64,
        "bos_token": "<|begin|>", "eos_token": "<|eot|>", "pad_token": "<|eot|>",
        "extra_special_tokens": ["<|eot|>", "<think>"], "model_specific_special_tokens": {"image_token": "<|image|>"},
    }))
    (tmp_path / "chat_template.jinja").write_text("{% for m in messages %}{{ m['content'] }}<|eot|>{% endfor %}")
    return tmp_path


def _check(tokenizer):
    # Llama's own class would pad left, Llama's and Qwen2's would grow the vocabulary by one.
    assert len(tokenizer) == len(WORDS)
    assert (tokenizer.padding_side, tokenizer.model_max_length) == ("right", 64)
    batch = tokenizer(["hello world", "world"], padding=True)
    assert dict(batch) == {"input_ids": [[4, 5], [5, 1]], "attention_mask": [[1, 1], [1, 0]]}
    assert (tokenizer.bos_token, tokenizer.eos_token, tokenizer.unk_token) == ("<|begin|>", "<|eot|>", None)
    assert {"<|begin|>", "<|eot|>", "<|image|>"} <= set(tokenizer.all_special_tokens)
    assert tokenizer.image_token == "<|image|>"
    assert tokenizer.decode([0, 3, 4, 1], skip_special_tokens=True).split() == ["<think>", "hello"]
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False) == "hello<|eot|>"


def test_it_loads_and_answers_the_same_on_both_versions(folder):
    _check(AutoTokenizer.from_pretrained(str(folder)))


def test_it_saves_pickles_and_copies_like_any_other(folder, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    assert type(tokenizer) is PreTrainedTokenizerFast
    _check(pickle.loads(pickle.dumps(tokenizer)))
    _check(copy.deepcopy(tokenizer))
    tokenizer.save_pretrained(str(tmp_path / "again"))
    (tmp_path / "again" / "config.json").write_text((folder / "config.json").read_text())
    _check(AutoTokenizer.from_pretrained(str(tmp_path / "again")))


def test_input_names_in_the_folder_win(folder):
    path = folder / "tokenizer_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "model_input_names": ["input_ids"]}))
    assert list(AutoTokenizer.from_pretrained(str(folder))("hello")) == ["input_ids"]


def test_other_class_names_and_a_second_patch_change_nothing():
    lookup = tokenization_auto.tokenizer_class_from_name
    patch_tokenizers_backend_class()
    assert tokenization_auto.tokenizer_class_from_name is lookup
    assert lookup("PreTrainedTokenizerFast") is PreTrainedTokenizerFast
    assert lookup("NoSuchTokenizer") is None


def test_the_gpu_and_the_cpu_path_install_it(monkeypatch):
    import importlib

    from unsloth_zoo.temporary_patches import TEMPORARY_PATCHES

    assert patch_tokenizers_backend_class in TEMPORARY_PATCHES
    cpu = importlib.import_module("unsloth_zoo.cpu")
    undone = tokenization_auto.tokenizer_class_from_name
    monkeypatch.setattr(tokenization_auto, "tokenizer_class_from_name", getattr(undone, "__wrapped__", undone))
    importlib.reload(cpu)
    assert tokenization_auto.tokenizer_class_from_name("TokenizersBackend") is not None


def test_the_cpu_path_accepts_a_list_and_leaves_transformers_5_alone(folder, monkeypatch):
    import importlib

    import transformers
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    init = PreTrainedTokenizerBase.__init__
    init = getattr(init, "_unsloth_original_init", init)
    monkeypatch.setattr(PreTrainedTokenizerBase, "__init__", init)
    importlib.reload(importlib.import_module("unsloth_zoo.cpu"))
    assert (PreTrainedTokenizerBase.__init__ is init) == (int(transformers.__version__.split(".")[0]) >= 5)
    path = folder / "tokenizer_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "tokenizer_class": "PreTrainedTokenizerFast"}))
    assert AutoTokenizer.from_pretrained(str(folder))("hello world")["input_ids"] == [4, 5]
