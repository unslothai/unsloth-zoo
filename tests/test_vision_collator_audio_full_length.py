# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""AF3 / Music Flamingo encoders take a fixed 30 s input; padding=True broke that."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unsloth_zoo.vision_utils import UnslothVisionDataCollator

REPO = "nvidia/audio-flamingo-3-hf"


def _processor():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "AudioFlamingo3Processor"):
        pytest.skip("transformers has no Audio Flamingo 3")
    try:
        return transformers.AutoProcessor.from_pretrained(REPO)
    except Exception as error:
        pytest.skip(f"{REPO} processor not reachable: {error}")


def _model(model_type):
    emb = SimpleNamespace(weight = torch.zeros(1, dtype = torch.float32))
    return SimpleNamespace(
        config = SimpleNamespace(torch_dtype = "float32", model_type = model_type),
        get_input_embeddings = lambda: emb,
    )


def _rows():
    rng = np.random.default_rng(0)
    rows = []
    for seconds in (1.0, 2.0):
        clip = rng.standard_normal(int(16000 * seconds)).astype(np.float32) * 0.1
        rows.append({"messages": [
            {"role": "user", "content": [{"type": "audio", "audio": clip},
                                         {"type": "text", "text": "Transcribe the audio."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "hello world"}]},
        ]})
    return rows


@pytest.mark.parametrize("model_type", ["audioflamingo3", "musicflamingo"])
def test_flamingo_features_stay_full_length(model_type):
    processor = _processor()
    batch = UnslothVisionDataCollator(_model(model_type), processor)(_rows())
    assert tuple(batch["input_features"].shape) == (2, 128, 3000)
    assert tuple(batch["input_features_mask"].shape) == (2, 3000)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert (batch["attention_mask"] == 0).any()
    assert ((batch["labels"] != -100) & (batch["attention_mask"] == 0)).sum() == 0
    assert (batch["labels"] != -100).sum() > 0


def test_other_models_keep_top_level_padding():
    processor = _processor()
    calls = []
    original = type(processor).__call__

    def recording(self, *args, **kwargs):
        calls.append(dict(kwargs))
        return original(self, *args, **kwargs)

    collator = UnslothVisionDataCollator(_model("qwen2_audio"), processor)
    type(processor).__call__ = recording
    try:
        batch = collator(_rows())
    finally:
        type(processor).__call__ = original
    assert calls and all(c.get("padding") is True and "text_kwargs" not in c for c in calls)
    assert batch["input_features"].shape[-1] < 3000


def test_pad_to_multiple_of_stays_off_fixed_length_audio():
    from unsloth_zoo.vision_utils import _text_only_padding

    kwargs = _text_only_padding({"padding": True, "pad_to_multiple_of": 512, "audio": [0]})
    assert kwargs == {"audio": [0], "text_kwargs": {"padding": True, "pad_to_multiple_of": 512}}
    assert _text_only_padding({"padding": True}) == {"text_kwargs": {"padding": True}}
