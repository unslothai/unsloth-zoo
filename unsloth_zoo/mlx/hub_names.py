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

import json
from pathlib import Path

import mlx.core as mx
from safetensors import safe_open

_STEP = 16  # tags are this far apart, so a constant that a loader adds can be told from a tag


def source_shapes(folder, *, vlm=False):
    folder = Path(folder)
    files = folder.glob("*.safetensors" if vlm else "model*.safetensors")
    index = folder / "model.safetensors.index.json"
    shards = set(json.loads(index.read_bytes())["weight_map"].values()) if vlm and index.is_file() else None
    shapes = {}
    for file in sorted(files):
        if (shards and file.name not in shards) or (not shards and file.name == "consolidated.safetensors"):
            continue
        with safe_open(file, framework="numpy") as weights:
            shapes.update((name, tuple(weights.get_slice(name).get_shape())) for name in weights.keys())
    return shapes


def transformers_shapes(config, *, vlm=False):
    """The names and shapes that transformers saves this model in; nothing is allocated for it."""
    import torch
    import transformers

    config = {key: value for key, value in config.items() if key not in ("quantization", "quantization_config")}
    model_class = transformers.AutoModelForImageTextToText if vlm else transformers.AutoModelForCausalLM
    with torch.device("meta"):
        model = model_class.from_config(transformers.AutoConfig.for_model(**config))
    state = model.state_dict()
    try:
        from transformers.core_model_loading import revert_weight_conversion
    except ImportError:
        pass  # transformers 4 has the names of the files
    else:
        state = revert_weight_conversion(model, state)
    return {name: tuple(value.shape) for name, value in state.items()}


def _lines(value):
    found, constants = [], set()
    for axis in range(max(value.ndim, 1)):
        for end in (0, -1):
            at = tuple(slice(None) if i == axis else end for i in range(value.ndim))
            line = mx.atleast_1d(value[at]).astype(mx.float32)
            tags = mx.round(line / _STEP)
            added = line - tags * _STEP
            low, high, tags = mx.min(added), mx.max(added), tags.astype(mx.int32)
            mx.eval(low, high, tags)
            if high.item() - low.item() > 1e-3:
                return None
            constants.add(round(low.item(), 3))
            found.append(tags.tolist())
    return (found, constants.pop()) if len(constants) == 1 else None


def _step(lines, axis):
    steps = set()
    for tags in lines[2 * axis:2 * axis + 2]:
        steps.update([b - a for a, b in zip(tags, tags[1:])] or [0])
    return steps.pop() if len(steps) == 1 else None


def _trace(value_shape, lines, later, along, sources, shapes):
    if lines is None or lines[0][0] != lines[0][1] or not all(0 <= i < len(sources) for i in lines[0][0]):
        return None
    if later is None or later[1] != lines[1] or later[0][0] != [i + len(sources) for i in lines[0][0]]:
        return None
    ids, added = lines[0][0], lines[1]
    stacked = len(set(ids)) > 1
    if (stacked and len(set(ids)) != len(ids)) or len({shapes[sources[i]] for i in ids}) != 1:
        return None
    order, join, span = [], None, (0, 1, 1)
    free = [axis for axis in range(int(stacked), len(value_shape)) if value_shape[axis] > 1]
    for axis, size in enumerate(shapes[sources[ids[0]]]):
        if size == 1:
            continue
        lines = _lines(along(axis))
        if not lines:
            return None
        steps = {at: _step(lines[0], at) for at in free}
        used = sorted((at for at in free if steps.get(at)), key=lambda at: -steps[at])
        if None in steps.values() or not used:
            return None
        whole = size
        for at in used:
            length, step = value_shape[at], steps[at]
            if at != used[-1]:
                if step * length != whole:
                    return None
                whole = step
            else:
                start = lines[0][2 * at][0]
                if step != 1 or not 0 <= start <= whole - length:
                    return None
                if length != whole:
                    if join is not None:
                        return None
                    join, span = len(order), (start, start + length, whole)
            free.remove(at)
            order.append(at - stacked)
    if free:
        return None
    order += [at for at in range(len(value_shape) - stacked) if at not in order]
    return [(sources[i], expert if stacked else None, order, join, *span, added) for expert, i in enumerate(ids if stacked else ids[:1])]


def base_layout(shapes, sanitize, parameters, trained=()):
    sources = list(shapes)

    def tagged(tags):
        given = {name: mx.broadcast_to(tags(i, shapes[name]), shapes[name]) for i, name in enumerate(sources)}
        return given, sanitize(dict(given))

    given, loaded = tagged(lambda i, shape: mx.array(i * _STEP, mx.float32))
    again = tagged(lambda i, shape: mx.array((i + len(sources)) * _STEP, mx.float32))[1]
    if any(name not in loaded or tuple(loaded[name].shape) != tuple(value.shape) for name, value in parameters.items()):
        return None
    kept = {id(value): i for i, value in enumerate(given.values())}
    same = {name: kept[id(loaded[name])] for name in parameters if id(loaded[name]) in kept}
    if same:
        # `weight += 1` keeps the array object, so the tags themselves are read too.
        tags = mx.stack([tensors[name][(0,) * loaded[name].ndim] for tensors in (loaded, again) for name in same]).tolist()
        same = {name: sources[i] for (name, i), first, second in zip(same.items(), tags, tags[len(same):])
                if (first, second) == (i * _STEP, (i + len(sources)) * _STEP)}
    along = []
    if len(same) < len(parameters):
        for axis in range(max(map(len, shapes.values()))):
            along.append(tagged(lambda i, shape: (mx.arange(shape[axis], dtype=mx.float32) * _STEP).reshape(
                -1, *[1] * (len(shape) - axis - 1)) if axis < len(shape) else mx.zeros((), mx.float32))[1])
    layout = {}
    for name in parameters:
        if name in same:
            pieces = [(same[name], None, None, None, 0, 1, 1, 0.0)]
        else:
            shape, lines, later = loaded[name].shape, _lines(loaded.pop(name)), _lines(again.pop(name))
            pieces = _trace(shape, lines, later, lambda axis: along[axis].pop(name), sources, shapes)
        if pieces is None:
            return None
        for source, *piece in pieces:
            layout.setdefault(source, []).append((name, *piece))
    for source, pieces in layout.items():
        if pieces[0][3] is None:
            for name in [piece[0] for piece in pieces[1:]]:
                # A tied head loads as a copy of the embedding: one of them is enough while they are equal.
                first = pieces[0][0]
                if (first in trained or name in trained) and not mx.array_equal(parameters[first], parameters[name]).item():
                    return None
            del pieces[1:]
            continue
        pieces.sort(key=lambda piece: piece[4])
        ends = [0] + [piece[5] for piece in pieces]
        if len({(piece[3], piece[6]) for piece in pieces}) != 1 or [piece[4] for piece in pieces] + [pieces[0][6]] != ends:
            return None
    return layout


def gpt_oss_layout(parameters):
    """transformers keeps gate and up of the experts in one tensor, a row of each in turn; mlx-lm splits them."""
    layout, shapes = {}, {}
    for name in sorted(parameters):
        shape, order, turns = tuple(parameters[name].shape), None, None
        head, experts, leaf = name.partition(".mlp.experts.")
        source = name
        if experts:
            projection, _, kind = leaf.partition(".")
            if projection in ("gate_proj", "up_proj"):
                projection, turns, shape = "gate_up_proj", len(shape), (shape[0], 2 * shape[1], *shape[2:])
            if kind == "weight":
                order, shape = [0, 2, 1], (shape[0], shape[2], shape[1])
            source = f"{head}{experts}{projection}" + ("_bias" if kind == "bias" else "")
        layout.setdefault(source, []).append((name, None, order, turns, 0, 1, 1, 0.0))
        shapes[source] = shape
    return layout, shapes


def to_base(weights, layout, shapes):
    restored = {}
    for source, pieces in layout.items():
        parts = []
        for name, expert, order, _, _, _, _, added in pieces:
            value = weights[name]
            if expert is not None:
                value = value[expert]
            if order is not None and order != sorted(order):
                value = value.transpose(order)
            if abs(added) > 1e-3:
                value = (value.astype(mx.float32) - added).astype(value.dtype)
            parts.append(value)
        join = pieces[0][3]
        value = parts[0] if len(parts) == 1 else (mx.stack if join == parts[0].ndim else mx.concatenate)(parts, axis=join)
        restored[source] = value if tuple(value.shape) == shapes[source] else value.reshape(shapes[source])
    weights.clear()
    return restored
