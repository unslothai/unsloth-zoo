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

"""Transformers 4 loads the tokenizers that Transformers 5 saves. No torch import: Apple Silicon installs have none."""

import functools

__all__ = [
    "before_transformers_5",
    "coerce_list_extra_special_tokens",
    "patch_tokenizers_backend_class",
]


def before_transformers_5():
    try:
        import transformers
        return int(transformers.__version__.split(".")[0]) < 5
    except Exception:
        return False


def coerce_list_extra_special_tokens():
    """For the CPU and Apple Silicon paths, which skip unsloth_zoo.temporary_patches. Version 5 accepts the list, so only on failure."""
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


def patch_tokenizers_backend_class():
    """`TokenizersBackend` is what Transformers 5 calls `PreTrainedTokenizerFast`.

    The tokenizer class of the model type is no replacement: Llama's pads left, and Llama's and Qwen2's
    each add a token of their own, which grows the vocabulary.
    """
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
        # The names Transformers 5 returns; 4 adds token_type_ids, which most models refuse.
        model_input_names = ["input_ids", "attention_mask"]

        def __init__(self, *args, **kwargs):
            # 5 renamed both: the list is additional_special_tokens in 4, the dict (image_token, ...) extra_special_tokens.
            tokens = kwargs.pop("extra_special_tokens", None)
            named = kwargs.pop("model_specific_special_tokens", None)
            if isinstance(tokens, dict):
                tokens, named = None, {**tokens, **(named or {})}
            super().__init__(*args, **kwargs)
            # Only names for tokens that tokenizer.json calls special: 4 would make any other one special too,
            # and skip_special_tokens would drop it from the text (<think>).
            special = {str(token) for token in self.added_tokens_decoder.values() if token.special}
            self.extra_special_tokens = {key: token for key, token in (named or {}).items() if str(token) in special}
            self._set_model_specific_special_tokens(self.extra_special_tokens)
            tokens = [token for token in tokens or [] if str(token) in special]
            if tokens and not self.additional_special_tokens:
                self._special_tokens_map["additional_special_tokens"] = tokens

        @classmethod
        def _from_pretrained(cls, *args, **kwargs):
            tokenizer = super()._from_pretrained(*args, **kwargs)
            if type(tokenizer) is TokenizersBackend:
                # A plain tokenizer from here on, so that it pickles and saves under a name every version has.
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
