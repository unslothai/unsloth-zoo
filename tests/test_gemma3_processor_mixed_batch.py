# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

pytest.importorskip("transformers")
from PIL import Image

TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"


def test_mixed_image_and_text_rows_are_all_kept():
    from transformers import AutoProcessor

    import unsloth_zoo.temporary_patches.gemma as gemma

    gemma.patch_Gemma3Processor()
    try:
        proc = AutoProcessor.from_pretrained(TINY)
    except OSError as e:
        pytest.skip(f"{TINY} not downloadable: {e}")
    img = Image.new("RGB", (32, 32), (255, 0, 0))
    text = [f"{proc.boi_token} What color?", "Just text.", "More text."]
    out = proc(text = text, images = [[img], [], []], padding = True)
    assert len(out["input_ids"]) == 3
    alone = proc(text = ["More text."], padding = True)["input_ids"][0]
    row = [t for t in out["input_ids"][2] if t != proc.tokenizer.pad_token_id]
    assert row == [t for t in alone if t != proc.tokenizer.pad_token_id]
