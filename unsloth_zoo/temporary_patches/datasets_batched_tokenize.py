# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import collections
import copy
import functools

__all__ = ["patch_datasets_map_batched_tokenize"]

from .common import TEMPORARY_PATCHES

_ROW_FUNCTIONS = {"tokenize_fn", "tokenize_row", "dpo_trainer_vision_process_row"}


class _Unsupported(Exception):
    pass


class _BatchTokenizer:
    """Stands in for the tokenizer or processor: pass one notes the texts asked for; pass two gets their ids in batches."""

    def __init__(self, tokenizer, calls = None):
        from transformers import ProcessorMixin
        self._tokenizer, self._is_processor = tokenizer, isinstance(tokenizer, ProcessorMixin)
        self._calls = collections.deque() if calls is None else calls

    # TRL asks whether it has a ProcessorMixin.
    __class__ = property(lambda self: type(self._tokenizer))

    def __getattr__(self, name):
        value = getattr(self._tokenizer, name)
        return _BatchTokenizer(value, self._calls) if self._is_processor and name == "tokenizer" else value

    def __len__(self):
        return len(self._tokenizer)

    def __call__(self, text = None, add_special_tokens = None, **kwargs):
        if not isinstance(text, str) or any(value is not None for value in kwargs.values()):
            raise _Unsupported
        return self._answer((text, add_special_tokens), lambda: (text, add_special_tokens))

    def apply_chat_template(self, conversation, tokenize = True, return_dict = None, **kwargs):
        from unsloth_zoo.dataset_utils import _only_text, _starts_with_bos
        tokenizer = self._tokenizer.tokenizer if self._is_processor else self._tokenizer
        if not tokenize or return_dict is not True or any(
            kwargs.get(k) for k in ("return_assistant_tokens_mask", "tokenizer_kwargs", "processor_kwargs", "padding",
                                    "truncation", "max_length", "return_tensors", "documents", "sanitize_control_tokens")
        ) or getattr(tokenizer, "sanitize_control_tokens", False) or self._is_processor and not _only_text(conversation):
            raise _Unsupported

        def render():
            text = self._tokenizer.apply_chat_template(conversation, tokenize = False, **kwargs)
            # As in apply_chat_template: a tokenizer adds no special tokens, a processor only to a text without BOS.
            bare = self._is_processor and not _starts_with_bos(text, tokenizer.bos_token)
            return text, None if bare else False

        return self._answer((conversation, kwargs), render)

    def _answer(self, asked, render):
        if self._calls and self._calls[0][-1] is not None:
            tokenizer, before, _, _, answer = self._calls.popleft()
            if tokenizer is not self._tokenizer or before != asked:
                raise _Unsupported
            return answer
        text, special = render()
        if not isinstance(text, str):
            raise _Unsupported
        self._calls.append([self._tokenizer, asked, text, special, None])
        # A processor answers one text with a batch of one.
        return {key: [[]] if self._is_processor else [] for key in ("input_ids", "attention_mask")}

    def _tokenize_calls(self):
        batches = {}
        for call in self._calls:
            batches.setdefault((call[0] is self._tokenizer, call[3]), []).append(call)
        if not batches:
            raise _Unsupported
        for (own, special), calls in batches.items():
            processor = own and self._is_processor
            kwargs = {"padding": False} if processor else {}
            if special is not None:
                kwargs["add_special_tokens"] = special
            out = calls[0][0](text = [call[2] for call in calls], **kwargs)
            if any(len(values) != len(calls) for values in out.values()) or processor and any(
                    0 in mask for mask in out.get("attention_mask", ())):
                raise _Unsupported
            for call, *values in zip(calls, *out.values()):
                call[-1] = dict(zip(out.keys(), [[value] for value in values] if processor else values))


class _TokenizeBatch:
    """checked: False until the first rows equal the function's own, None once they differ (then always row by row)."""

    def __init__(self, function, tokenizer_key):
        self.function, self.tokenizer_key, self.checked, self.seen = function, tokenizer_key, False, set()

    def __getstate__(self):
        # Hashed for the cache file name: only what decides the rows. Raise "version" when the rows of a batch change.
        return {"function": self.function, "tokenizer_key": self.tokenizer_key, "checked": False, "seen": set(), "version": 2}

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
        if batch._calls:
            raise _Unsupported
        return out

    def rows(self, rows, tokenizer, kwargs):
        if self.checked is None:
            return self._one_by_one(rows, tokenizer, kwargs)
        from unsloth_zoo.dataset_utils import _row_parts, _rows_to_check
        untouched = rows
        try:
            at = _rows_to_check(rows, self.seen, not self.checked)
            if at: untouched = copy.deepcopy(rows)
            out = [row for part in _row_parts(rows) for row in self._together(part, tokenizer, kwargs)]
            if self._one_by_one([copy.deepcopy(untouched[i]) for i in at], tokenizer, kwargs) != [out[i] for i in at]:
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
    def _row(self, row, kwargs):
        new = self.function({key: [value] for key, value in row.items()}, **kwargs)
        return {key: value[0] for key, value in new.items()}


def _batched_form(function, kwargs):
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
    from transformers import PreTrainedTokenizerFast, ProcessorMixin
    if isinstance(tokenizer, ProcessorMixin):
        tokenizer = getattr(tokenizer, "tokenizer", None)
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
    try:
        from datasets import Dataset
    except Exception:
        return
    from unsloth_zoo.dataset_num_proc import workers_that_pay
    original = Dataset.map
    if getattr(original, "_unsloth_batched_tokenize", False):
        return

    @functools.wraps(original)
    def map(self, function = None, *args, **kwargs):
        if kwargs.get("num_proc") is not None:
            kwargs["num_proc"] = workers_that_pay(kwargs["num_proc"], self)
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
