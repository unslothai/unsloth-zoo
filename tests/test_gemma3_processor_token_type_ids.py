# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

pytest.importorskip("transformers")
from PIL import Image

TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"


def _processor():
    from transformers import AutoProcessor
    try:
        return AutoProcessor.from_pretrained(TINY)
    except OSError as e:  # Skip only on OSError; API breaks must fail.
        pytest.skip(f"{TINY} not downloadable: {e}")


@pytest.mark.parametrize("batch", [1, 2])
def test_token_type_ids_mark_image_soft_tokens(batch):
    from unsloth_zoo.temporary_patches.gemma import patch_Gemma3Processor
    patch_Gemma3Processor()
    proc = _processor()
    soft = proc.tokenizer.image_token_id
    img = Image.new("RGB", (32, 32), (255, 0, 0))
    texts = [f"{proc.tokenizer.bos_token}<start_of_turn>user\n{proc.boi_token}What is this{'?' * (i + 1)}<end_of_turn>\n"
             for i in range(batch)]
    out = proc(text=texts, images=[[img]] * batch, padding=True, return_tensors="pt")
    for ids, tti in zip(out["input_ids"].tolist(), out["token_type_ids"].tolist()):
        assert tti == [int(i == soft) for i in ids]
        assert sum(tti) == proc.image_seq_length
