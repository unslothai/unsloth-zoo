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

"""TRL tokenizes preference rows one text at a time; a whole batch of texts at once uses every core of the CPU."""

import copy
import functools

__all__ = ["patch_datasets_map_batched_tokenize"]

from .common import TEMPORARY_PATCHES

# TRL's own functions: 1.x nests tokenize_fn in _prepare_dataset, others are the method tokenize_row. The reward trainer
# of 0.2x has a batched _tokenize that loops over the rows.
_ROW_FUNCTIONS = {"tokenize_fn", "tokenize_row"}
_CHECKED_ROWS = 8


class _Unsupported(Exception):
    pass


class _BatchTokenizer:
    """Stands in for the tokenizer while TRL's function runs twice over a batch: the first run notes the texts it asks
    for, the second gets their ids from one call of the real tokenizer. TRL's own logic stays as it is."""

    def __init__(self, tokenizer):
        self._tokenizer, self._calls, self._ids, self._at = tokenizer, [], None, 0

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __len__(self):
        return len(self._tokenizer)

    def __call__(self, text = None, add_special_tokens = True, **kwargs):
        if kwargs or not isinstance(text, str):
            raise _Unsupported
        return self._answer(text, lambda: text, add_special_tokens)

    def apply_chat_template(self, conversation, tokenize = True, return_dict = None, **kwargs):
        if not tokenize or return_dict is not True or any(
            kwargs.get(k) for k in ("return_assistant_tokens_mask", "tokenizer_kwargs", "padding", "truncation",
                                    "max_length", "return_tensors", "documents")
        ):
            raise _Unsupported
        render = lambda: self._tokenizer.apply_chat_template(conversation, tokenize = False, **kwargs)
        return self._answer((conversation, kwargs), render, False)

    def _answer(self, asked, render, add_special_tokens):
        if self._ids is None:
            text = render()
            if not isinstance(text, str):
                raise _Unsupported
            self._calls.append((asked, text, add_special_tokens))
            return {"input_ids": [], "attention_mask": []}
        before, _, special = self._calls[self._at]
        if before != asked or special != add_special_tokens:
            raise _Unsupported
        self._at += 1
        return self._ids[self._at - 1]

    def _tokenize_calls(self):
        self._ids = [None] * len(self._calls)
        for special in {special for _, _, special in self._calls}:
            at = [i for i, call in enumerate(self._calls) if call[2] == special]
            out = self._tokenizer([self._calls[i][1] for i in at], add_special_tokens = special)
            for i, *values in zip(at, *out.values()):
                self._ids[i] = dict(zip(out.keys(), values))


class _TokenizeBatch:
    """Batched form of a tokenizing function. The first rows are compared with the function's own result; if they
    differ, or it asks the tokenizer for something else than ids, every row goes through it one by one."""

    def __init__(self, function, tokenizer_key):
        # tokenizer_key: the keyword that carries the tokenizer; None: the trainer's own processing_class (ORPO, CPO).
        self.function, self.tokenizer_key, self.checked = function, tokenizer_key, False

    def __getstate__(self):
        # Hashed for the cache file name: only what decides the rows.
        return {"function": self.function, "tokenizer_key": self.tokenizer_key, "checked": False}

    def _one_by_one(self, rows, tokenizer, kwargs):
        if self.tokenizer_key is not None:
            return [self._row(row, {**kwargs, self.tokenizer_key: tokenizer}) for row in rows]
        trainer = self.function.__self__
        own, trainer.processing_class = trainer.processing_class, tokenizer
        try:
            return [self._row(row, kwargs) for row in rows]
        finally:
            trainer.processing_class = own

    def _row(self, row, kwargs):
        seen = dict(row)
        new = self.function(seen, **kwargs)
        # The reward function also changes columns of its row, and `datasets` keeps those.
        return {**{k: v for k, v in seen.items() if k not in row or v is not row[k]}, **new}

    def _together(self, rows, tokenizer, kwargs):
        batch = _BatchTokenizer(tokenizer)
        self._one_by_one(rows, batch, kwargs)
        batch._tokenize_calls()
        out = self._one_by_one(rows, batch, kwargs)
        if batch._at != len(batch._calls):
            raise _Unsupported
        return out

    def rows(self, rows, tokenizer, kwargs):
        if self.checked is None:
            return self._one_by_one(rows, tokenizer, kwargs)
        untouched = rows if self.checked else copy.deepcopy(rows)
        try:
            out = self._together(rows, tokenizer, kwargs)
            if not self.checked:
                if self._one_by_one(copy.deepcopy(untouched[:_CHECKED_ROWS]), tokenizer, kwargs) != out[:_CHECKED_ROWS]:
                    raise _Unsupported
                self.checked = True
            return out
        except Exception:
            # An error of the function itself is raised again here, at its own row.
            self.checked = None
            return self._one_by_one(untouched, tokenizer, kwargs)

    def __call__(self, batch, **kwargs):
        if self.tokenizer_key is None:
            tokenizer = self.function.__self__.processing_class
        else:
            tokenizer = kwargs.pop(self.tokenizer_key)
        names = list(batch.keys())
        rows = [dict(zip(names, values)) for values in zip(*(batch[name] for name in names))]
        out = self.rows(rows, tokenizer, kwargs)
        keys = dict.fromkeys(key for row in out for key in row)
        return {key: [row.get(key) for row in out] for key in keys}


class _TokenizeLoop(_TokenizeBatch):
    """The same for a function that takes a batch and asks the tokenizer for one row after the other."""

    def _row(self, row, kwargs):
        new = self.function({key: [value] for key, value in row.items()}, **kwargs)
        return {key: value[0] for key, value in new.items()}


def _batched_form(function, kwargs):
    """The batched form of one of TRL's own tokenizing functions, or None."""
    name, tokenizer = getattr(function, "__name__", None), None
    where = f"{getattr(function, '__module__', '')}.{getattr(function, '__qualname__', '')}"
    if any(kwargs.get(k) for k in ("with_indices", "with_rank", "input_columns")):
        return None
    # Unsloth's rewritten trainers keep TRL's qualified names.
    if name in _ROW_FUNCTIONS and "Trainer." in where and not kwargs.get("batched"):
        form = _TokenizeBatch
    elif name == "_tokenize" and "reward" in where.lower() and kwargs.get("batched"):
        form = _TokenizeLoop
    else:
        return None
    fn_kwargs = kwargs.get("fn_kwargs") or {}
    key = next((k for k in ("processing_class", "tokenizer") if k in fn_kwargs), None)
    if key is not None:
        tokenizer = fn_kwargs[key]
    else:
        tokenizer = getattr(getattr(function, "__self__", None), "processing_class", None)
    from transformers import PreTrainedTokenizerFast
    return form(function, key) if isinstance(tokenizer, PreTrainedTokenizerFast) else None


def _has_media(dataset):
    # Building whole rows would decode every picture or clip.
    from datasets import Audio, Image, Video

    def media(feature):
        if isinstance(feature, dict):
            return any(map(media, feature.values()))
        if isinstance(feature, (list, tuple)):
            return any(map(media, feature))
        return isinstance(feature, (Audio, Image, Video)) or media(getattr(feature, "feature", ()))

    return media(dict(dataset.features))


def patch_datasets_map_batched_tokenize():
    """The rows stay equal; tests/test_datasets_batched_tokenize.py compares them with TRL's row by row result."""
    try:
        from datasets import Dataset
    except Exception:
        return
    original = Dataset.map
    if getattr(original, "_unsloth_batched_tokenize", False):
        return

    @functools.wraps(original)
    def map(self, function = None, *args, **kwargs):
        together = None if args else _batched_form(function, kwargs)
        if together is None or self.format["type"] is not None or _has_media(self):
            return original(self, function, *args, **kwargs)
        from unsloth_zoo.dataset_utils import _tokenizer_threads
        with _tokenizer_threads(kwargs.get("num_proc")):
            return original(self, together, **{**kwargs, "batched": True})

    map._unsloth_batched_tokenize = True
    Dataset.map = map
    return True


TEMPORARY_PATCHES.append(patch_datasets_map_batched_tokenize)
