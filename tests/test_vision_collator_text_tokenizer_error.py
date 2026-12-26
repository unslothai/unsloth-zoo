# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""unslothai/notebooks#124"""

import pytest

from unsloth_zoo.vision_utils import UnslothVisionDataCollator


def _text_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_object = Tokenizer(WordLevel({"[UNK]": 0}, unk_token = "[UNK]")))


def test_text_tokenizer_error_names_type_and_fix():
    tok = _text_tokenizer()
    with pytest.raises(TypeError) as e:
        UnslothVisionDataCollator(object(), tok)
    msg = str(e.value)
    assert "requires an image or audio processor" in msg
    assert type(tok).__name__ in msg
    assert "FastVisionModel.from_pretrained" in msg
    assert "preprocessor_config.json" in msg
