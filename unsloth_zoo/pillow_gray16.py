# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Pillow clips 16-bit grayscale at 255 when it converts to RGB, so an X-ray or a depth map became a blank white page."""

import functools

__all__ = ["patch_pillow_gray16"]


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
        # If over 5% of the pixels are above 255, scale: the brightest 0.35% become white. Fewer (missing data, debris) stay clipped.
        if mode in ("RGB", "RGBA") and self.mode[0] == "I" and 0 not in self.size:
            import numpy as np
            step = max(1, min(self.size) // 512)
            clipped, white = np.percentile(np.asarray(self)[::step, ::step], (95, 99.65))
            if clipped > 255:
                self = original(self, "I").point(lambda value: value * (255.001 / white))
        return original(self, mode, *args, **kwargs)

    convert._unsloth_gray16 = True
    Image.Image.convert = convert
