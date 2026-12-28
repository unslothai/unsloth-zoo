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

"""Pillow clips 16-bit grayscale at 255 when it converts to RGB: an X-ray became a blank white page. UNSLOTH_SCALE_GRAY16=0 turns the fix off."""

import functools
import os
import sys

__all__ = ["patch_pillow_gray16", "scales_gray16"]

# Callers that feed vision models (diffusers and Studio's image pages keep Pillow's result). __main__: notebooks convert before inference.
_PACKAGES = frozenset((
    "__main__", "__mp_main__", "mistral_common", "mlx_vlm", "qwen_vl_utils", "transformers",
    "transformers_modules", "trl", "unsloth", "unsloth_zoo", "vllm",
))
_STUDIO_TRAINING = ("core.training.trainer", "core.training.worker", "utils.datasets")


def scales_gray16(image):
    mode = getattr(image, "mode", None) or ""
    return mode.startswith("I") and os.environ.get("UNSLOTH_SCALE_GRAY16", "1") != "0"


def _feeds_a_vision_model(caller):
    return caller.partition(".")[0] in _PACKAGES or caller.startswith(_STUDIO_TRAINING)


def _scaled(image):
    """The picture with its brightest 0.35% white, or as it is if at most 5% of the pixels exceed 255."""
    import numpy as np
    from PIL import Image
    pixels = np.asarray(image)
    sample = pixels.ravel()
    if sample.size > 1 << 18:  # random: a regular grid can hit only the bad pixels of a detector
        sample = sample[np.random.default_rng(0).integers(0, sample.size, 1 << 18)]
    # Saturated or "no data" pixels must not set the white level; a PNG can name its own as the transparent value.
    sample = sample[(sample != 65535) & (sample != image.info.get("transparency", 65535))]
    if np.count_nonzero(sample > 255) <= 0.05 * sample.size:
        return image
    white = np.percentile(sample, 99.65)
    # Not convert("I"): Pillow clips I;16N there too.
    scaled = Image.fromarray((pixels * np.float32(255.001 / white)).astype(np.int32))
    scaled.info = image.info.copy()
    return scaled


def patch_pillow_gray16():
    try:
        from PIL import Image
    except ImportError:
        return
    original = Image.Image.convert
    if getattr(original, "_unsloth_gray16", False):
        return

    @functools.wraps(original)
    def convert(self, mode = None, *args, **kwargs):
        if (mode in ("RGB", "RGBA") and scales_gray16(self) and 0 not in self.size
                and _feeds_a_vision_model(sys._getframe(1).f_globals.get("__name__") or "")):
            self.load()
            scaled = _scaled(self)
            if scaled is not self and mode == "RGBA" and "transparency" in self.info:
                alpha = original(self, mode).getchannel("A")  # its 16-bit key would match the wrong scaled pixels
                del scaled.info["transparency"]
                self = original(scaled, mode, *args, **kwargs)
                self.putalpha(alpha)
                return self
            self = scaled
        return original(self, mode, *args, **kwargs)

    convert._unsloth_gray16 = True
    Image.Image.convert = convert
