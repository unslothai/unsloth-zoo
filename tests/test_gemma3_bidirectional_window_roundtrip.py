# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

pytest.importorskip("transformers")
try:
    from transformers.models.gemma3 import Gemma3TextConfig
except Exception:  # pragma: no cover
    pytest.skip(reason = "transformers build without the gemma3 model", allow_module_level = True)

import inspect

if "use_bidirectional_attention" not in inspect.signature(Gemma3TextConfig.__init__).parameters:
    pytest.skip(
        reason = "transformers < 4.57 has no bidirectional Gemma3, so no window conversion to round trip",
        allow_module_level = True,
    )

from unsloth_zoo.temporary_patches import gemma as gemma_patches


def _patch():
    getattr(gemma_patches, "patch_Gemma3TextConfig_bidirectional_window", lambda: None)()


@pytest.mark.parametrize("window", [512, 4])
def test_bidirectional_window_survives_save_and_reload(tmp_path, window):
    _patch()
    config = Gemma3TextConfig(
        use_bidirectional_attention = True, sliding_window = window, num_hidden_layers = 2
    )
    # Init conversion of sliding_window varies by transformers.
    loaded = config.sliding_window
    assert loaded < window
    for _ in range(3):
        config.save_pretrained(tmp_path)
        config = Gemma3TextConfig.from_pretrained(tmp_path)
        assert config.sliding_window == loaded
    assert config.to_dict()["sliding_window"] == window


def test_causal_window_unchanged(tmp_path):
    _patch()
    config = Gemma3TextConfig(sliding_window = 512, num_hidden_layers = 2)
    config.save_pretrained(tmp_path)
    assert Gemma3TextConfig.from_pretrained(tmp_path).sliding_window == 512
    assert config.to_dict()["sliding_window"] == 512
