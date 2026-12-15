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

"""A bidirectional Gemma3 (EmbeddingGemma) config keeps its sliding window across save / reload."""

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
    # The init conversion is version specific (4.57: w // 2 + 1, 5.27: w // 2); only stability is pinned.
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
