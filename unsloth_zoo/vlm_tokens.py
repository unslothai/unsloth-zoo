# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Shared by CUDA and MLX: import neither torch nor mlx here."""

import mmap
import sys
import time
from collections.abc import Mapping
from contextlib import contextmanager

__all__ = [
    "IMAGE_TOKENS",
    "AUDIO_TOKENS",
    "VLM_PLACEHOLDER_TOKENS",
]

IMAGE_TOKENS = [
    "<|image|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<image>",
    "</image>",
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "<image_soft_token>",
    "<start_of_image>",
    "<end_of_image>",
    "<|image>",
    "<image|>",
    "<|video|>",
    "<|START_OF_IMG|>",
    "<|END_OF_IMG|>",
    "<|IMG_LINE_BREAK|>",
    "<|IMG_PATCH|>",
    "<img>",
    "</img>",
    "<IMG_CONTEXT>",
    "<video>",
    "<|IMAGE|>",
    "<|VIDEO|>",
    "<|vision_bos|>",
    "<|vision_eos|>",
    "<|media_begin|>",
    "<|media_content|>",
    "<|media_pad|>",
    "<|media_end|>",
    "<im_start>",
    "<im_end>",
    "<im_patch>",
    "<im_col>",
    "<low_res_im_start>",
    "<im_low>",
    "<frame_start>",
    "<frame_end>",
]

AUDIO_TOKENS = [
    "<|audio|>",
    "<|audio>",
    "<audio|>",
    "<audio_soft_token>",
    "<start_of_audio>",
    "<end_of_audio>",
    "<so_embedding>",     # Nemotron Nano Omni (sound)
    "<so_start>",
    "<so_end>",
    "<|AUDIO|>",
    "<|audio_bos|>",
    "<|audio_eos|>",
]

VLM_PLACEHOLDER_TOKENS = IMAGE_TOKENS + AUDIO_TOKENS


def text_turns_as_parts(messages, keep = ()):
    return [
        {**message, "content": [{"type": "text", "text": message["content"]}]}
        if isinstance(message, Mapping) and isinstance(message.get("content"), str) and message.get("role") not in keep
        else message for message in messages
    ]


# Shared memory: forked dataloader workers would each tell it again.
_images_placed_told = mmap.mmap(-1, 1)


def tell_column_images_placed():
    if _images_placed_told[0]: return
    _images_placed_told[0] = 1
    print("Unsloth: Your rows have an `images` or `image` column and plain text turns, so the images go in front of the first "
          "user turn, as in TRL. To place them yourself, use {'type': 'image'} parts.")


@contextmanager
def column_images_not_told():
    told, _images_placed_told[0] = _images_placed_told[0], 1
    try: yield
    finally: _images_placed_told[0] = told


def as_image_column(images):
    bare = hasattr(images, "getbands") or isinstance(images, (str, bytes, bytearray, Mapping)) and len(images) > 0
    return [images] if bare else images


def column_image_count(images):
    """One array of pixels counts 0: the loaders would go through its rows."""
    if isinstance(images, (list, tuple)):
        if any(isinstance(image, (list, tuple)) for image in images): return 0
    elif getattr(images, "ndim", 0) != 4 and not (getattr(images, "ndim", 0) == 1 and images.dtype == object):
        return 0
    return sum(image is not None for image in images)


def single_image_column(row, messages, markers):
    """TRL reads an `image` column as `images = [image]`. None if the turns have no place for exactly one picture."""
    if not isinstance(row, Mapping) or row.get("image") is None or row.get("images") is not None: return None
    images = row["image"]
    images = [images] if getattr(images, "ndim", 0) in (2, 3) else as_image_column(images)
    if column_image_count(images) != 1 or not isinstance(messages, (list, tuple)): return None
    turns = [message for message in messages if isinstance(message, Mapping)]
    for message in turns:
        content = message.get("content")
        for part in content if isinstance(content, (list, tuple)) else ():
            if not isinstance(part, Mapping): continue
            keys = ("image", "image_url", "input_image") + (("url", "path", "base64") if part.get("type") == "image" else ())
            if any(part.get(key) is not None for key in keys): return None
    markers = list(markers() if callable(markers) else markers)
    placed = place_column_images(messages, 1, markers) is not messages
    return images if placed or image_places(turns, markers) in (None, 1) else None


class PictureRows(dict):
    """What a run learned about its `image` column: which kinds of rows take a picture."""
    told = dead_links = 0
    dead_seconds = 0.0

    def tell(self, say, message):
        self.told += 1
        if self.told <= 8: say(message + (" Further rows are not named." if self.told == 8 else ""))

    def takes(self, key, trial, say):
        if key not in self:
            if len(self) >= 64: return any(self.values())
            try:
                with column_images_not_told(): trial()
                self[key] = True
            except Exception as error:
                self[key] = False
                self.tell(say, f"this model cannot use the `image` column of a row, so the row trains on its text only: {error}")
        return self[key]

    def read(self, images, load, say):
        """None if they cannot be read. Links that only time out must not stall every row."""
        image = next(image for image in images if image is not None)
        if isinstance(image, Mapping): image = image.get("path") or image.get("url")
        link = isinstance(image, str) and image.startswith(("http://", "https://"))
        if link and self.dead_links >= 8 and self.dead_seconds > 60: return None
        start = time.monotonic()
        try:
            loaded = load(images)
        except Exception as error:
            if link:
                self.dead_links += 1
                self.dead_seconds += time.monotonic() - start
            self.tell(say, f"could not read the `image` column of a row, so it is left out: {error}")
            return None
        if link: self.dead_links = float("-inf")
        return loaded


def collate_image_column_rows(collate, rows, known, say):
    """Rows whose picture stops the batch (cut by max_seq_length, for example) train on their text, as without the column."""
    try:
        return collate(rows)
    except Exception as error:
        text = [{**row, "image": None} if _only_the_column_has_an_image(row) else row for row in rows]
        if all(new is old for new, old in zip(text, rows)): raise

        def collates(row):
            try: collate([row])
            except Exception: return False
            return True

        for kept in ([row if new is row or collates(row) else new for new, row in zip(text, rows)], text):
            try: batch = collate(kept)
            except Exception: continue
            known().tell(say, f"the picture in the `image` column of a row cannot be used, so the row trains on its text only: {error}")
            return batch
        raise


def _only_the_column_has_an_image(row):
    if not isinstance(row, Mapping) or row.get("image") is None or row.get("images") is not None: return False
    for name in ("messages", "conversations", "prompt", "completion"):
        turns = row.get(name)
        for turn in turns if isinstance(turns, (list, tuple)) else ():
            content = turn.get("content") if isinstance(turn, Mapping) else None
            for part in content if isinstance(content, (list, tuple)) else ():
                if isinstance(part, Mapping) and part.get("type") in ("image", "image_url", "input_image"): return False
    return True


def short_row(row, messages, markers, picture):
    """The row with `picture` and each text cut to its image markers, and a key for rows a chat template treats alike."""
    def short(text): return "".join(marker for marker in markers if marker in text) + "a"
    turns, key = [], []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str): kind = content = short(content)
        elif isinstance(content, (list, tuple)):
            content = [
                {**part, "text": short(part["text"])} if isinstance(part, Mapping) and isinstance(part.get("text"), str) else part
                for part in content
            ]
            kind = frozenset((part.get("type"), part.get("text")) if isinstance(part, Mapping) else None for part in content)
        else: kind = None
        filled = frozenset(name for name, value in message.items() if value is not None)
        turns.append({**message, "content": content}); key.append((message.get("role"), kind, filled))
    row = {**row, "images": [picture]}
    if "prompt" not in row or "completion" not in row: row["messages"] = turns
    elif isinstance(row["prompt"], list):
        split = len(row["prompt"])
        row["prompt"] = turns[:split]
        if isinstance(row["completion"], list): row["completion"] = turns[split:]
    else: row["prompt"] = turns[0]["content"]
    if isinstance(row.get("completion"), str): row["completion"] = "a"
    # Not the order of the turns: every length of chat would be a kind of its own.
    return row, (key[0] if key else None, frozenset(key), bool(row.get("tools")), bool(row.get("chat_template_kwargs")))


def image_places(messages, markers):
    """None if the texts number their images (<|image_1|>), else the number of places."""
    places = 0
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        for part in content if isinstance(content, (list, tuple)) else (content,):
            if isinstance(part, Mapping):
                places += part.get("type") in ("image", "image_url", "input_image")
                part = part.get("text")
            if not isinstance(part, str): continue
            if "<|image_1|>" in part: return None
            places += max((part.count(marker) for marker in markers), default = 0)
    return places


def place_column_images(messages, count, markers):
    """TRL's rule for an `images` column: every image goes in front of the first user turn that is a plain string."""
    if not count or not isinstance(messages, (list, tuple)): return messages
    target = None
    for i, message in enumerate(messages):
        if not isinstance(message, Mapping): return messages
        content = message.get("content")
        parts = content if isinstance(content, (list, tuple)) else (content,)
        for part in parts:
            if isinstance(part, Mapping):
                if part.get("type") in ("image", "image_url", "input_image") or part.get("image") is not None:
                    return messages
                part = part.get("text")
            if isinstance(part, str) and any(marker in part for marker in markers): return messages
        if target is None and message.get("role") == "user" and isinstance(content, str): target = i
    if target is None: return messages
    placed = text_turns_as_parts(messages)
    placed[target]["content"][:0] = [{"type": "image"} for _ in range(count)]
    return placed

# Token count is fixed for these models, so a 512 pixel limit would only blur.
_FIXED_BUDGET_MODEL_TYPES = (
    "gemma3", "gemma3n", "gemma4", "gemma4_unified", "paligemma", "idefics3", "smolvlm", "mllama",
    "llava", "vipllava",
)


def _processor_image_size(image_processor, width, height):
    if not getattr(image_processor, "do_resize", False): return None
    module = sys.modules.get(type(image_processor).__module__)
    preserving = getattr(module, "get_aspect_ratio_preserving_size", None)
    tokens = getattr(image_processor, "max_soft_tokens", None)
    if preserving is not None and tokens:
        pooling = image_processor.pooling_kernel_size
        try:
            height, width = preserving(height, width, image_processor.patch_size, tokens * pooling ** 2, pooling)
        except ValueError:
            return None
        return width, height
    size = getattr(image_processor, "size", None)
    size_of = size.get if isinstance(size, Mapping) else lambda k: getattr(size, k, None)
    longest = size_of("longest_edge")
    if longest and getattr(image_processor, "max_image_size", None):
        # Matches Idefics3 / SmolVLM, which round the short side up to even.
        aspect = width / height
        side = int(longest / aspect if width >= height else longest * aspect)
        side = max(1, side + side % 2)
        return (longest, side) if width >= height else (side, longest)
    canvas = getattr(module, "get_optimal_tiled_canvas", None)
    if canvas is not None:  # Mllama: `size` is one tile, not the output size
        tiles, tile = image_processor.max_image_tiles, size_of("height")
        grid = tuple(canvas(height, width, tiles, tile))
        height, width = module.get_image_size_fit_to_canvas(height, width, *grid, tile)
        # 1600x801 gets 4 tiles, but only 2 once it is 1120x560: such an image stays whole.
        return (int(width), int(height)) if tuple(canvas(height, width, tiles, tile)) == grid else None
    # Padding (LLaVA) and whole patches (Pixtral) keep the aspect ratio, so `size` is not the output size.
    if getattr(image_processor, "do_pad", False) or getattr(image_processor, "patch_size", None): return None
    shortest = size_of("shortest_edge")
    if shortest and getattr(image_processor, "do_center_crop", False):
        long_side = int(shortest * max(width, height) / min(width, height))
        return (long_side, shortest) if width >= height else (shortest, long_side)
    height, width = size_of("height"), size_of("width")
    if height and width and not getattr(image_processor, "do_pan_and_scan", False):
        return int(width), int(height)
    return None


def _shrink_to_processor_size(image_processor, img):
    from .pillow_gray16 import scales_gray16  # not at the top: this file is also loaded by its path
    w, h = img.size
    target = _processor_image_size(image_processor, w, h)
    if target is None or target[0] * target[1] >= w * h: return img
    if _processor_image_size(image_processor, *target) != target:
        # Gemma 4 would stretch 1008x576 again to 1056x576; keep the aspect ratio at 2x the target.
        scale = 2 * max(target[0] / w, target[1] / h)
        smaller = (round(w * scale), round(h * scale))
        if scale >= 1 or _processor_image_size(image_processor, *smaller) != target: return img
        target = smaller
    if img.mode in ("1", "P") or scales_gray16(img): img = img.convert("RGB")  # PIL resizes 1 and P with NEAREST, and 16 bits must be scaled first
    return img.resize(target, getattr(image_processor, "resample", None))
