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

"""No torch import: Apple Silicon installs have none."""

import functools
import inspect
import json
import re

__all__ = [
    "before_transformers_5",
    "coerce_list_extra_special_tokens",
    "patch_tokenizers_backend_class",
    "patch_named_tokenizers_from_transformers_5",
]


def before_transformers_5():
    try:
        import transformers
        return int(transformers.__version__.split(".")[0]) < 5
    except Exception:
        return False


def coerce_list_extra_special_tokens():
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception:
        return
    init = PreTrainedTokenizerBase.__init__
    if getattr(init, "_unsloth_extra_special_tokens_patched", False):
        return

    def patched_init(*args, **kwargs):
        if not isinstance(kwargs.get("extra_special_tokens"), list):
            return init(*args, **kwargs)
        try:
            return init(*args, **kwargs)
        except AttributeError as e:
            if "keys" not in str(e):
                raise
            kwargs["extra_special_tokens"] = {}
            return init(*args, **kwargs)

    patched_init._unsloth_extra_special_tokens_patched = True
    patched_init._unsloth_original_init = init
    PreTrainedTokenizerBase.__init__ = patched_init


def _name_special_tokens(tokenizer, tokens, named):
    # Name only tokens that tokenizer.json marks special: any other would be dropped by skip_special_tokens (e.g. <think>).
    special = {str(token) for token in tokenizer.added_tokens_decoder.values() if token.special}
    tokenizer.extra_special_tokens = {key: token for key, token in (named or {}).items() if str(token) in special}
    tokenizer._set_model_specific_special_tokens(tokenizer.extra_special_tokens)
    tokens = [token for token in tokens or [] if str(token) in special]
    if tokens and not tokenizer.additional_special_tokens:
        tokenizer._special_tokens_map["additional_special_tokens"] = tokens


def patch_tokenizers_backend_class():
    """The model type's tokenizer class is no replacement: Llama's pads left, and Llama's and Qwen2's each add a token, growing the vocabulary."""
    if not before_transformers_5():
        return
    try:
        from transformers import PreTrainedTokenizerFast
        from transformers.models.auto import tokenization_auto
        from_name = tokenization_auto.tokenizer_class_from_name
        if from_name("TokenizersBackend") is not None:
            return
    except Exception:
        return

    class TokenizersBackend(PreTrainedTokenizerFast):
        model_input_names = ["input_ids", "attention_mask"]

        def __init__(self, *args, **kwargs):
            # Renamed in 5: the list is additional_special_tokens in 4, the dict extra_special_tokens.
            tokens = kwargs.pop("extra_special_tokens", None)
            named = kwargs.pop("model_specific_special_tokens", None)
            if isinstance(tokens, dict):
                tokens, named = None, {**tokens, **(named or {})}
            super().__init__(*args, **kwargs)
            _name_special_tokens(self, tokens, named)

        @classmethod
        def _from_pretrained(cls, *args, **kwargs):
            tokenizer = super()._from_pretrained(*args, **kwargs)
            if type(tokenizer) is TokenizersBackend:
                # So that it pickles, and saves under a class name both versions read.
                tokenizer.__class__ = PreTrainedTokenizerFast
                tokenizer.model_input_names = list(tokenizer.model_input_names)
                tokenizer.init_kwargs.setdefault("model_input_names", tokenizer.model_input_names)
            return tokenizer

    @functools.wraps(from_name)
    def tokenizer_class_from_name(class_name):
        if class_name == "TokenizersBackend":
            return TokenizersBackend
        return from_name(class_name)

    tokenization_auto.tokenizer_class_from_name = tokenizer_class_from_name


def _added_around_text(tokenizer_file):
    """The special tokens that tokenizer.json puts before and after a text, None when it does not say."""
    # Only the start of the file is read, the whole one can take a second. Quotes inside a JSON string are escaped,
    # so nothing else matches.
    text, found = "", None
    with open(tokenizer_file, encoding="utf-8") as file:
        while chunk := file.read(1 << 20):
            text += chunk
            field = re.search(r'"post_processor"\s*:\s*', text)
            if field:
                try:
                    found = json.JSONDecoder().raw_decode(text, field.end())[0]
                    break
                except ValueError:
                    pass  # it goes on in the next part
    before, after = [], []
    for part in (found or {}).get("processors", [found]):
        kind = (part or {}).get("type")
        if kind == "TemplateProcessing":
            ids = [piece.get("SpecialToken", {}).get("id") for piece in part["single"]]
            before, after = ids[:ids.index(None)] + before, after + ids[ids.index(None) + 1:]
        elif kind not in (None, "ByteLevel"):
            return None
    return before, after


def patch_named_tokenizers_from_transformers_5():
    """The same for a tokenizer that kept the name of its class (GemmaTokenizer, Qwen2Tokenizer, WhisperTokenizer, ...)."""
    if not before_transformers_5():
        return
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        original = PreTrainedTokenizerBase.__dict__["_from_pretrained"].__func__
        if hasattr(original, "_unsloth_original"):
            return
    except Exception:
        return

    @functools.wraps(original)
    def _from_pretrained(cls, resolved_vocab_files, *args, **kwargs):
        config = {}
        try:
            with open(resolved_vocab_files["tokenizer_config_file"], encoding="utf-8") as file:
                config = json.load(file)
        except Exception:
            pass
        # Only Transformers 5 writes "backend".
        if "backend" not in config or cls.__name__ == "TokenizersBackend":
            return original(cls, resolved_vocab_files, *args, **kwargs)

        tokens, named = config.get("extra_special_tokens"), config.get("model_specific_special_tokens")
        if isinstance(tokens, dict):
            tokens, named = None, {**tokens, **(named or {})}
        asked = "extra_special_tokens" in kwargs
        kwargs.setdefault("extra_special_tokens", {})
        if hasattr(cls, "update_post_processor") or "add_bos_token" in inspect.signature(cls.__init__).parameters:
            # 5 adds what tokenizer.json says. The Llama and Gemma classes of 4, fast and slow, add a BOS unless told otherwise.
            try:
                around = _added_around_text(resolved_vocab_files["tokenizer_file"])
            except Exception:
                around = None
            for name, side in (("bos_token", 0), ("eos_token", 1)):
                if around is not None and f"add_{name}" not in config:
                    token = kwargs.get(name, config.get(name))
                    token = token.get("content") if isinstance(token, dict) else str(token)
                    kwargs.setdefault(f"add_{name}", token in around[side])
        tokenizer = original(cls, resolved_vocab_files, *args, **kwargs)
        if not asked:
            _name_special_tokens(tokenizer, tokens, named)
        for key in ("backend", "is_local", "local_files_only", "model_specific_special_tokens"):
            tokenizer.init_kwargs.pop(key, None)
        return tokenizer

    _from_pretrained._unsloth_original = original
    PreTrainedTokenizerBase._from_pretrained = classmethod(_from_pretrained)
