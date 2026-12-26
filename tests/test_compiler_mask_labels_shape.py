# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import re
from pathlib import Path

import torch

_SOURCE = (Path(__file__).resolve().parents[1] / "unsloth_zoo" / "compiler.py").read_text(encoding = "utf-8")


def _helper():
    block = re.search(r"\ndef mask_attention_mask_out\(.*?\n    return labels\n", _SOURCE, flags = re.DOTALL).group(0)
    ns = {}
    exec(block, ns)
    return ns["mask_attention_mask_out"]


def test_matching_mask_still_masks_padding():
    labels = torch.tensor([[5, 6, 7], [8, 9, 10]])
    out = _helper()(labels.clone(), torch.tensor([[1, 1, 0], [1, 0, 0]]))
    assert out.tolist() == [[5, 6, -100], [8, -100, -100]]


def test_text_encoder_mask_leaves_musicgen_codebook_labels_alone():
    labels = torch.randint(0, 10, (2, 50, 4))  # decoder frames x codebooks
    out = _helper()(labels.clone(), torch.ones(2, 7, dtype = torch.long))
    assert torch.equal(out, labels)


def test_codebook_labels_are_left_alone_even_when_lengths_match():
    labels = torch.randint(0, 10, (2, 7, 4))  # same length, other modality
    mask = torch.tensor([[1] * 7, [1] * 5 + [0] * 2])
    assert torch.equal(_helper()(labels.clone(), mask), labels)
