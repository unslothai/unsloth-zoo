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


"""Transparent pictures as the stock image processor sees them: white behind them since Transformers 5.21, alpha dropped
by most processors before that. A dropped alpha shows the hidden color: black text on transparent black is a black page."""

import weakref

__all__ = ["has_transparency", "picture_to_rgb"]

_RULES, _DEFAULT_RULES = weakref.WeakKeyDictionary(), {}


def has_transparency(image):
    return "A" in image.getbands() or image.info.get("transparency") is not None


def _on_white(image):
    from PIL import Image
    if image.mode != "RGBA": image = image.convert("RGBA")
    if image.getchannel("A").getextrema()[0] == 255: return image.convert("RGB")  # nothing shines through: faster
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(image, mask = image)
    return rgb


def _values(output):
    """Every array in it: the pixels are not always under "pixel_values" (Phi-4), nor always float32 (Llama 4)."""
    import numpy as np
    if hasattr(output, "keys"): output = [output[key] for key in sorted(output.keys())]
    if isinstance(output, (list, tuple)): return [x for part in output for x in _values(part)]
    if hasattr(output, "cpu"): output = output.float().cpu()
    return [np.asarray(output)]


def _probe(image_processor, keyed):
    """Transparent black through the processor: "white", "drop", or "own" for another background."""
    import numpy as np
    from PIL import Image

    size = (64, 64)
    if keyed:
        clear = Image.new("RGB", size)
        clear.info["transparency"] = (0, 0, 0)
    else:
        clear = Image.new("RGBA", size, (0, 0, 0, 0))
    try:
        if image_processor is None:
            from transformers.image_transforms import convert_to_rgb
            # Before 5.21 there is no `return_numpy`, and the alpha is dropped.
            return "white" if (convert_to_rgb(clear, return_numpy = True) == 255).all() else "drop"
        got, black, white = (
            _values(image_processor(images = [image], return_tensors = "pt"))
            for image in (clear, Image.new("RGB", size), Image.new("RGB", size, "white"))
        )
    except Exception:
        return "drop"  # it takes only RGB
    def same(a, b): return len(a) == len(b) and all(map(np.array_equal, a, b))
    if same(black, white): return _probe(None, keyed)  # Pix2Struct normalizes each picture: one color tells nothing
    if same(got, black): return "drop"
    if same(got, white): return "white"
    # Four channels came out (Fuyu): the model takes only RGB.
    return "own" if [x.shape for x in got] == [x.shape for x in black] else "drop"


def _rule(image_processor, keyed):
    """The answer of _probe, asked once per processor object."""
    if image_processor is None:
        known = _DEFAULT_RULES
    else:
        try: known = _RULES.setdefault(image_processor, {})
        except TypeError: known = {}  # it cannot be a key
    key = (getattr(image_processor, "do_convert_rgb", None), keyed)
    if key not in known: known[key] = _probe(image_processor, keyed)
    return known[key]


def picture_to_rgb(image, image_processor = None):
    """`image` in RGB, with the background that `image_processor` puts behind transparent pixels.

    None: the rule of the installed Transformers. False: drop the alpha. A processor with a background of its own (Inkling 2)
    gets the picture in RGBA."""
    keyed = image.mode == "RGB"  # the color in info["transparency"] is the clear one; some processors ignore that
    if keyed and image.info.get("transparency") is None: return image
    if not has_transparency(image): return image.convert("RGB")
    rule = "drop" if image_processor is False else _rule(image_processor, keyed)
    if rule == "white": return _on_white(image)
    if rule == "own": return image if image.mode == "RGBA" else image.convert("RGBA")
    return image if keyed else image.convert("RGB")
