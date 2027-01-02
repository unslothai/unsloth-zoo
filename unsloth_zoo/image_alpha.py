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


"""Transparent pictures as the stock image processor sees them: white behind them since Transformers 5.21; before that most processors drop the alpha, so the hidden color shows."""

import functools
import sys
import weakref

__all__ = ["has_transparency", "patch_transformers_palette_alpha", "patch_vllm_palette_alpha", "picture_to_rgb"]

_RULES, _DEFAULT_RULES = weakref.WeakKeyDictionary(), {}


def _palette_has_alpha(image):
    # Pillow 13.1 keeps the transparency of a palette PNG in the palette alone.
    return getattr(image, "mode", None) == "P" and image.palette is not None and image.palette.mode == "RGBA"


def has_transparency(image):
    return "A" in image.getbands() or image.info.get("transparency") is not None or _palette_has_alpha(image)


def patch_transformers_palette_alpha():
    """GRPO, DPO and inference give pictures to the processor itself, which looks for the alphas only in `info`."""
    try:
        from transformers.image_transforms import convert_to_rgb as original
    except ImportError:
        return
    if getattr(original, "_unsloth_palette_alpha", False): return

    @functools.wraps(original)
    def convert_to_rgb(image, *args, **kwargs):
        return original(image.convert("RGBA") if _palette_has_alpha(image) else image, *args, **kwargs)

    convert_to_rgb._unsloth_palette_alpha = True
    for name, module in list(sys.modules.items()):
        if not name.startswith("transformers."): continue
        for key in ("convert_to_rgb", "convert_to_rgb_pil"):
            if getattr(module, "__dict__", {}).get(key) is original: setattr(module, key, convert_to_rgb)


def patch_vllm_palette_alpha():
    """vLLM converts the pictures of a rollout itself: they must match what the training step sees."""
    try:
        from vllm.multimodal import image as vllm_image
        original = vllm_image._has_transparency
    except (ImportError, AttributeError):
        return  # older vLLM leaves it to the processor
    if getattr(original, "_unsloth_palette_alpha", False): return

    @functools.wraps(original)
    def _has_transparency(image):
        return original(image) or _palette_has_alpha(image)

    _has_transparency._unsloth_palette_alpha = True
    vllm_image._has_transparency = _has_transparency


def _on_white(image):
    from PIL import Image
    if image.mode != "RGBA": image = image.convert("RGBA")
    if image.getchannel("A").getextrema()[0] == 255: return image.convert("RGB")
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
    if image_processor is None:
        known = _DEFAULT_RULES
    else:
        try: known = _RULES.setdefault(image_processor, {})
        except TypeError: known = {}
    key = (getattr(image_processor, "do_convert_rgb", None), keyed)
    if key not in known: known[key] = _probe(image_processor, keyed)
    return known[key]


def picture_to_rgb(image, image_processor = None):
    """`image` as `image_processor` shows its transparent pixels. None: installed Transformers rule. False: drop alpha. Own background (Inkling 2): RGBA."""
    keyed = image.mode == "RGB"  # the color in info["transparency"] is the clear one; some processors ignore that
    if keyed and image.info.get("transparency") is None: return image
    if not has_transparency(image): return image.convert("RGB")
    rule = "drop" if image_processor is False else _rule(image_processor, keyed)
    if rule == "white": return _on_white(image)
    if rule == "own": return image if image.mode == "RGBA" else image.convert("RGBA")
    return image if keyed else image.convert("RGB")
