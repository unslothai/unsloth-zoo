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


@pytest.mark.parametrize("rows", [[2, 0], [0, 2], [2, 1, 0], [0, 3, 0], [1, 1], [2, 1]])
def test_crops_follow_their_image_whatever_row_it_is_in(rows):
    from transformers import AutoProcessor

    import unsloth_zoo.temporary_patches.gemma as gemma

    gemma.patch_Gemma3Processor()
    try:
        proc = AutoProcessor.from_pretrained(TINY)
    except OSError as e:
        pytest.skip(f"{TINY} not downloadable: {e}")
    # Only every second image is wide enough for crops, so counts put on another image or row show.
    pictures = [Image.new("RGB", (192, 64) if i % 2 else (64, 64)) for i in range(sum(rows))]
    images = [[pictures.pop(0) for _ in range(count)] for count in rows]
    text = ["Look: " + f"{proc.boi_token} and " * count + "what now?" for count in rows]
    crops = dict(
        do_pan_and_scan = True,
        pan_and_scan_min_crop_size = 16,
        pan_and_scan_max_num_crops = 2,
        pan_and_scan_min_ratio_to_activate = 1.2,
        padding = True,
    )
    batch = proc(text = text, images = images, **crops)
    pad = proc.tokenizer.pad_token_id
    seen = 0
    for i, count in enumerate(rows):
        alone = proc(text = [text[i]], images = [images[i]] if count else None, **(crops if count else {}))
        assert [t for t in batch["input_ids"][i] if t != pad] == [t for t in alone["input_ids"][0] if t != pad]
        seen += len(alone["pixel_values"]) if count else 0
    assert len(batch["pixel_values"]) == seen > sum(rows)
