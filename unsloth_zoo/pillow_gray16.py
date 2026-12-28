# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Pillow clips 16-bit grayscale at 255 when it converts to RGB, so an X-ray or a depth map became a blank white page.

Only calls that prepare a picture for a vision model are changed; UNSLOTH_SCALE_GRAY16=0 turns it off."""

import functools
import os
import sys

__all__ = ["patch_pillow_gray16"]

# By caller, so that diffusers, Studio's image pages and other libraries keep Pillow's result.
# __main__: notebooks convert a picture themselves before inference, and training must see the same one.
_PACKAGES = frozenset((
    "__main__", "__mp_main__", "mistral_common", "mlx_vlm", "qwen_vl_utils", "transformers",
    "transformers_modules", "trl", "unsloth", "unsloth_zoo", "vllm",
))
_STUDIO_TRAINING = ("core.training.trainer", "core.training.worker", "utils.datasets")


def _scales_for(caller):
    return ((caller.partition(".")[0] in _PACKAGES or caller.startswith(_STUDIO_TRAINING))
            and os.environ.get("UNSLOTH_SCALE_GRAY16", "1") != "0")


def _scaled(image):
    """The picture with its brightest 0.35% white, or as it is if at most 5% of the pixels exceed 255."""
    import numpy as np
    from PIL import Image
    pixels = np.asarray(image)
    step = int(pixels.size ** 0.5) // 512 or 1
    sample = pixels[::step, ::step]
    sample = sample[sample != 65535]  # saturated or "no data": white either way
    if not sample.size:
        return image
    clipped, white = np.percentile(sample, (95, 99.65))
    if clipped <= 255:
        return image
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
        if (mode in ("RGB", "RGBA") and self.mode.startswith("I") and 0 not in self.size
                and _scales_for(sys._getframe(1).f_globals.get("__name__") or "")):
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
