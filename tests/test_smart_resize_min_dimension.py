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

"""smart_resize shrank the short side to 0 for an extreme aspect ratio under a small max_pixels, so fetch_image then failed in PIL."""
import itertools

from PIL import Image

from unsloth_zoo.vision_utils import fetch_image, smart_resize


def test_extreme_aspect_ratio_keeps_one_factor_on_the_short_side():
    assert smart_resize(28, 5600, max_pixels = 100352) == (28, 4480)
    assert smart_resize(5600, 28, max_pixels = 100352) == (4480, 28)


def test_both_dimensions_are_always_positive_multiples_of_the_factor():
    for h, w in [(28, 5600), (5600, 28), (30, 6000), (6000, 30)]:
        out = smart_resize(h, w, max_pixels = 100352)
        assert all(d >= 28 and d % 28 == 0 for d in out), (h, w, out)


def test_matches_the_transformers_qwen2_vl_processor():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as hf_smart_resize

    sizes = [28, 30, 57, 113, 448, 999, 2048, 5600]
    for (h, w), max_pixels in itertools.product(itertools.product(sizes, sizes), [3136, 100352, 1_003_520]):
        if max(h, w) / min(h, w) > 200:
            continue
        expected = hf_smart_resize(h, w, factor = 28, min_pixels = 3136, max_pixels = max_pixels)
        assert smart_resize(h, w, factor = 28, min_pixels = 3136, max_pixels = max_pixels) == expected, (h, w, max_pixels)


def test_ordinary_downscale_is_unchanged():
    assert smart_resize(4000, 3000, max_pixels = 1_000_000) == (1148, 840)


def test_fetch_image_with_a_thin_strip_and_a_small_max_pixels():
    image = fetch_image({"image": Image.new("RGB", (5600, 28)), "max_pixels": 100352})
    assert image.height == 28 and image.width > 0
