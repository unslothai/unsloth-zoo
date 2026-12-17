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

"""Image prompts on the GRPO PrefixGrouper stream (Qwen-style M-RoPE vision models): each prompt's image tokens
run once instead of num_generations times. Images only: video, tiled and token_type_ids layouts keep the full-row
forward. UNSLOTH_GRPO_PREFIX_GROUPER_VISION=0 turns it off (read per call)."""

__all__ = [
    "grpo_vision_prefix_model",
    "grpo_vision_prefix_supported",
    "grpo_vision_prefix_row_key",
    "grpo_vision_prefix_kwargs",
    "grpo_vision_prefix_layout",
    "grpo_vision_prefix_verify",
    "grpo_vision_prefix_record",
]

import os

import torch

# Vision keys whose layouts this module does not map onto the flat stream.
_UNSUPPORTED_KEYS = (
    "pixel_values_videos",
    "video_grid_thw",
    "second_per_grid_ts",
    "token_type_ids",
    "pixel_attention_mask",
    "image_sizes",
    "spatial_shapes",
    "num_tiles",
    "image_position_ids",
    "pixel_position_ids",
)
_ROPE_MODEL = "_unsloth_grpo_vision_rope_model"
_PAIRED = "_unsloth_grpo_vision_lone_image_paired"


def grpo_vision_prefix_model(model):
    """The submodule that owns get_rope_index and the multimodal forward, or None."""
    if model is None:
        return None
    cached = model.__dict__.get(_ROPE_MODEL, None)
    if cached is not None:
        return cached or None
    found = None
    for module in model.modules():
        if (
            callable(getattr(module, "get_rope_index", None))
            and hasattr(module, "language_model")
            and getattr(getattr(module, "config", None), "image_token_id", None) is not None
        ):
            found = module
            break
    model.__dict__[_ROPE_MODEL] = found if found is not None else False
    return found


def _num_images(vision, total_rows):
    counts = vision.get("num_images", None)
    grid = vision["image_grid_thw"]
    if counts is None:
        # One image per row is the only layout num_images may be left out for.
        if grid.shape[0] != total_rows:
            raise ValueError("num_images is missing and image_grid_thw is not one image per row")
        return [1] * total_rows
    if hasattr(counts, "tolist"):
        counts = counts.tolist()
    counts = [int(c) for c in counts]
    if len(counts) != total_rows or sum(counts) != grid.shape[0]:
        raise ValueError(f"num_images {counts} does not match {total_rows} rows / {grid.shape[0]} images")
    return counts


def _image_spans(image_grid_thw, counts):
    """Per row: (first image, image count, first patch row, patch rows)."""
    patches = image_grid_thw.prod(-1).tolist()
    spans, img, row = [], 0, 0
    for n in counts:
        p = sum(patches[img : img + n])
        spans.append((img, n, row, p))
        img += n
        row += p
    return spans


def grpo_vision_prefix_supported(model, vision, total_rows = None):
    """True when this batch's vision inputs can ride the PrefixGrouper stream."""
    if os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_VISION", "1").lower() in ("0", "false", "no", "off"):
        return False
    if not vision or not torch.is_tensor(vision.get("pixel_values", None)):
        return False
    if not torch.is_tensor(vision.get("image_grid_thw", None)):
        return False
    if any(vision.get(key, None) is not None for key in _UNSUPPORTED_KEYS):
        return False
    if grpo_vision_prefix_model(model) is None:
        return False
    if total_rows is not None:
        try:
            counts = _num_images(vision, total_rows)
        except ValueError:
            return False
        patches = int(vision["image_grid_thw"].prod(-1).sum())
        if patches != vision["pixel_values"].shape[0] or not any(counts):
            return False
    return True


def grpo_vision_prefix_row_key(vision, total_rows):
    """[rows] long ids, equal only for rows whose grids and pixels are equal (fingerprint first, then torch.equal)."""
    pixel_values = vision["pixel_values"]
    grid = vision["image_grid_thw"]
    spans = _image_spans(grid, _num_images(vision, total_rows))
    flat = pixel_values.reshape(pixel_values.shape[0], -1)
    zero = flat.new_zeros((), dtype = torch.float32)
    prints = []
    for (_, _, p0, p) in spans:
        block = flat[p0 : p0 + p]
        if p == 0:
            prints.append(torch.stack([zero, zero, zero]))
            continue
        prints.append(torch.stack([
            block.sum(dtype = torch.float32),
            block[:, 1::2].sum(dtype = torch.float32),
            block[::7].sum(dtype = torch.float32),
        ]))
    prints = torch.stack(prints).tolist()  # one host read
    grids = grid.tolist()
    keys, seen, next_id = [], {}, 0
    for r, (i0, n, p0, p) in enumerate(spans):
        sig = (tuple(map(tuple, grids[i0 : i0 + n])), tuple(prints[r]))
        candidates = seen.setdefault(sig, [])
        for key, rep in candidates:
            q0, q = spans[rep][2], spans[rep][3]
            if q == p and torch.equal(flat[p0 : p0 + p], flat[q0 : q0 + q]):
                keys.append(key)
                break
        else:
            candidates.append((next_id, r))
            keys.append(next_id)
            next_id += 1
    return torch.tensor(keys, dtype = torch.long)


def grpo_vision_prefix_kwargs(model, layout, input_ids, attention_mask, vision):
    """Forward kwargs for the layout's flat stream: each group's vision rows and [4, 1, T] position ids (row 0 the
    stream's own text positions, rows 1-3 each flat token's full-row (t, h, w))."""
    rope_model = grpo_vision_prefix_model(model)
    if rope_model is None or getattr(layout, "src_rows", None) is None:
        raise RuntimeError("PrefixGrouper vision: no rope model or no layout source map")
    total_rows = input_ids.shape[0]
    grid = vision["image_grid_thw"]
    counts = _num_images(vision, total_rows)
    image_token_id = rope_model.config.image_token_id
    # Rebuilt from the ids, as for the full-row forward: generation changed the row length.
    mm_token_type_ids = (input_ids == image_token_id).to(torch.int)
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    pos3, _ = rope_model.get_rope_index(
        input_ids,
        mm_token_type_ids = mm_token_type_ids,
        image_grid_thw = grid,
        video_grid_thw = None,
        attention_mask = attention_mask.to(torch.long),
    )
    device = pos3.device
    rows = layout.src_rows.to(device)
    cols = layout.src_cols.to(device)
    position_ids = torch.cat(
        [layout.position_ids.to(device).reshape(1, 1, -1), pos3[:, rows, cols].unsqueeze(1)],
        dim = 0,
    )
    spans = _image_spans(grid, counts)
    image_index, patch_ranges = [], []
    for r in layout.prefix_rows.tolist():
        i0, n, p0, p = spans[r]
        image_index.extend(range(i0, i0 + n))
        patch_ranges.append((p0, p))
    pixel_values = vision["pixel_values"]
    if not image_index:
        return {"position_ids": position_ids}
    patch_index = torch.cat([torch.arange(p0, p0 + p) for p0, p in patch_ranges]).to(pixel_values.device)
    kwargs = {
        "position_ids": position_ids,
        "pixel_values": pixel_values.index_select(0, patch_index),
        "image_grid_thw": grid.index_select(0, torch.tensor(image_index, device = grid.device)),
    }
    # The stream must hold exactly the placeholders these images fill.
    n_tokens = int((layout.flat_ids == image_token_id).sum())
    merge = getattr(getattr(rope_model, "visual", None), "spatial_merge_size", None)
    if merge is not None:
        expect = int(kwargs["image_grid_thw"].prod(-1).sum()) // (merge * merge)
        if n_tokens != expect:
            raise RuntimeError(f"PrefixGrouper vision: {n_tokens} image tokens in the stream, {expect} from the images")
    return kwargs


def grpo_vision_prefix_layout(
    model, build_layout, input_ids, attention_mask, vision, logits_to_keep, pad_id, num_generations,
    max_segment_cap = None,
):
    """The shared-prefix layout of an image batch, or None when the builder declines it. Rows stay left-padded
    (left-packing would move the M-RoPE positions) and share a prefix only when their images are equal too."""
    total_rows = input_ids.shape[0]
    layout = build_layout(
        input_ids, logits_to_keep, pad_id, num_generations,
        torch.zeros(total_rows, dtype = torch.long, device = input_ids.device),
        max_segment_cap = max_segment_cap,
        real_mask = attention_mask.to(torch.bool),
        row_key = grpo_vision_prefix_row_key(vision, total_rows),
    )
    if layout is None:
        return None
    layout.forward_kwargs = grpo_vision_prefix_kwargs(model, layout, input_ids, attention_mask, vision)
    # Trusted apart from text layouts: a verified text structure says nothing about this stream.
    layout.signature = ("vision",) + tuple(layout.signature)
    if not model.__dict__.get(_PAIRED, False):
        # vision_dedup pairs a repeated image (compiled towers specialise batch 1): ask the same for a lone image.
        from .vision_dedup import image_dedup_enabled, pair_lone_images
        if image_dedup_enabled() and pair_lone_images(model):
            model.__dict__[_PAIRED] = True
    return layout


def _training_stance():
    """Drop an eager_on_recompile stance Unsloth's inference forwards left on, so the no-grad check still compiles."""
    if torch.compiler.is_compiling():
        return
    try:
        import torch._dynamo.eval_frame as eval_frame
        from .temporary_patches.utils import UNSLOTH_INFERENCE_RUNS, unsloth_owns_stance, unsloth_release_stance
    except Exception:
        return
    current = getattr(eval_frame, "_stance", None)
    if getattr(current, "stance", None) != "eager_on_recompile" or not unsloth_owns_stance(current):
        return
    UNSLOTH_INFERENCE_RUNS[0] = 0
    previous = unsloth_release_stance(current)
    if previous is not None and hasattr(eval_frame, "_set_stance"):
        eval_frame._set_stance(previous)
    else:
        torch.compiler.set_stance(stance = "default", skip_guard_eval_unsafe = False)


# bf16, Qwen3.5-4B: a correct stream reads 0.13 to 0.45; wrong positions 1.27 and up, a wrong image 11 and up.
def grpo_vision_prefix_verify(
    model, layout, input_ids, attention_mask, vision, logits_to_keep, rows_per_chunk, score, autocast = None,
):
    """(max, mean) |log-prob difference| over the layout's targets, flat stream vs the padded full-row forward. Both
    run under no_grad through score(hidden_or_logits [1, n, D], target_ids [1, n]) -> [1, n] log-probs."""
    from contextlib import nullcontext

    total_rows, L = input_ids.shape
    counts = _num_images(vision, total_rows)
    spans = _image_spans(vision["image_grid_thw"], counts)
    tgt_rows, tgt_cols = layout.tgt_rows, layout.tgt_cols
    image_token_id = grpo_vision_prefix_model(model).config.image_token_id
    keep = logits_to_keep + 1
    _training_stance()
    with torch.no_grad(), (autocast if autocast is not None else nullcontext()):
        h = model(
            input_ids = layout.flat_ids, prefix_seg_info = layout.prefix_seg_info, use_cache = False,
            **layout.forward_kwargs,
        ).logits
        dev = h.device
        stream = score(
            h[0, layout.tgt_pred.to(dev)].unsqueeze(0), layout.flat_ids[0, layout.tgt_flat].to(dev).unsqueeze(0),
        )[0].float()
        h = None
        full = torch.empty_like(stream)
        for lo in range(0, total_rows, rows_per_chunk):
            hi = min(lo + rows_per_chunk, total_rows)
            sel = ((tgt_rows >= lo) & (tgt_rows < hi)).nonzero(as_tuple = True)[0]
            if sel.numel() == 0:
                continue
            i0, p0 = spans[lo][0], spans[lo][2]
            i1 = spans[hi - 1][0] + spans[hi - 1][1]
            p1 = spans[hi - 1][2] + spans[hi - 1][3]
            ids = input_ids[lo:hi]
            kwargs = dict(
                input_ids = ids,
                attention_mask = None if attention_mask is None else attention_mask[lo:hi],
                mm_token_type_ids = (ids == image_token_id).to(torch.int),
                logits_to_keep = keep,
            )
            if i1 > i0:
                kwargs["pixel_values"] = vision["pixel_values"][p0:p1]
                kwargs["image_grid_thw"] = vision["image_grid_thw"][i0:i1]
            h = model(**kwargs).logits  # the last keep columns
            if h.shape[1] != keep:
                raise RuntimeError(f"PrefixGrouper vision verify: expected {keep} kept columns, got {h.shape[1]}")
            r = (tgt_rows[sel] - lo).to(dev)
            c = tgt_cols[sel].to(dev)
            # Column c is predicted from c - 1; the kept window starts at column L - keep.
            full[sel.to(full.device)] = score(
                h[r, c - 1 - (L - keep)].unsqueeze(0), ids.to(dev)[r, c].unsqueeze(0),
            )[0].float().to(full.device)
            h = None
    diff = (stream - full).abs()
    dmax, dmean = torch.stack([diff.max(), diff.mean()]).tolist()
    return dmax, dmean


# Borderline checks in a row (tol_ok <= max < tol_kill) before a signature is given up.
_BORDERLINE_TRIES = 3


def grpo_vision_prefix_record(model, layout, diff, tol_ok, tol_kill, kind = "grad"):
    """Record an image layout's first-use check ("grad" or "nograd"); True when trusted (diff under tol_ok). tol_kill
    and over is unsafe for good; in between falls back and rechecks, up to _BORDERLINE_TRIES times in a row."""
    verified_name = f"_unsloth_prefix_grouper_{kind}_verified"
    unsafe_name = f"_unsloth_prefix_grouper_{kind}_unsafe"
    tries_name = f"_unsloth_prefix_grouper_{kind}_vision_tries"
    signature = layout.signature
    verified = getattr(model, verified_name, None)
    if not isinstance(verified, dict):
        verified = {}
    tries = getattr(model, tries_name, None)
    if not isinstance(tries, dict):
        tries = {}
        setattr(model, tries_name, tries)
    if diff < tol_ok:
        # Power-of-two envelope per signature, as the text path keeps it.
        T = 1 << (int(layout.flat_ids.shape[1]) - 1).bit_length()
        S = 1 << int(layout.position_ids.max()).bit_length()
        old = verified.get(signature, (0, 0))
        verified[signature] = (max(T, old[0]), max(S, old[1]))
        setattr(model, verified_name, verified)
        tries.pop(signature, None)
        return True
    tries[signature] = tries.get(signature, 0) + 1
    # The scorer drops only signatures it never verified (a later mismatch is a 16-bit tail), as for text.
    if (diff >= tol_kill or tries[signature] >= _BORDERLINE_TRIES) and (kind == "grad" or signature not in verified):
        unsafe = getattr(model, unsafe_name, None)
        if unsafe is None:
            unsafe = set()
        unsafe.add(signature)
        setattr(model, unsafe_name, unsafe)
    return False
