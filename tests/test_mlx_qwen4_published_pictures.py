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

"""The published MLX repo of Qwen4-35B-A3B stores its picture patches' weight flattened; it loads as the same layer."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)
vision = pytest.importorskip("mlx_vlm.models.qwen3_vl.vision")  # Qwen4 uses its picture tower
loader = pytest.importorskip("unsloth_zoo.mlx.loader")


def test_flattened_patch_weights_load_as_the_convolution_they_were_made_from():
    config = SimpleNamespace(in_channels = 3, temporal_patch_size = 2, patch_size = 16)
    model = SimpleNamespace(config = SimpleNamespace(vision_config = config), vision_tower = True, language_model = nn.Module())
    embed = vision.PatchEmbed(patch_size = 16, temporal_patch_size = 2, in_channels = 3, hidden_size = 32)
    flat = mx.random.normal((32, 3 * 2 * 16 * 16), key = mx.random.key(0))  # as in the repo: (width, channels * frames * height * width)
    weights = {"model.vision_tower.patch_embed.proj.weight": flat, "model.vision_tower.patch_embed.proj.bias": mx.ones((32,)),
               "model.vision_tower.pos_embed.weight": mx.ones((9, 32)), "model.layers.0.x.weight": mx.ones((1,))}
    loaded = loader._from_qwen4_mlx_lm_layout(model, weights)
    assert loaded["vision_tower.pos_embed.weight"].shape == (9, 32)  # other 2-D weights stay as they are
    embed.proj.weight, embed.proj.bias = (loaded[f"vision_tower.patch_embed.proj.{name}"] for name in ("weight", "bias"))
    patches = mx.random.normal((5, 3 * 2 * 16 * 16), key = mx.random.key(1))
    assert mx.allclose(embed(patches), patches @ flat.T + 1, rtol = 1e-4, atol = 1e-4).item()
