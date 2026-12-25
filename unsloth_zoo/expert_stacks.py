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

"""Per-expert tensors (experts.0.gate_proj.weight) of a merged save written as the stacks its model reads.

Quantized repositories store every expert on its own. Most models have a Transformers converter that stacks them at
load. Gemma 4 has none: its 16-bit repositories hold experts.gate_up_proj and experts.down_proj, and with other names
Transformers only warns and leaves every expert with random weights.
"""

import json
import os
import re
import stat
import tempfile

import torch

__all__ = ["stack_per_expert_weights"]

_KEY = re.compile(r"(?P<prefix>.+\.experts)\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight")
_STACKS = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
_STACK_NAME = re.compile(r"experts\\?\.(gate_up_proj|down_proj)")
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
_COPY_BYTES = 16 << 20


def _header(path):
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


def _live_stacks(model):
    """The expert modules of `model` that hold their weights as stacks."""
    return [m for m in model.modules() if all(m._parameters.get(stack) is not None for stack in _STACKS)]


def _shape(module, stack):
    param = module._parameters[stack]
    return tuple(getattr(param, "_original_shape", None) or param.shape)


def _transformers_stacks_them(model, keys):
    """Whether a Transformers converter of this model, or of a part of it, reads these per-expert names."""
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except ImportError:
        return True  # Transformers 4 has a module per expert
    names = set()
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None:
            names.update((type(module).__name__, getattr(config, "model_type", None)))
    for name in filter(None, names):
        try:
            transforms = get_checkpoint_conversion_mapping(name) or ()
        except Exception:
            continue
        for transform in transforms:
            if not any(_STACK_NAME.search(str(t)) for t in getattr(transform, "target_patterns", None) or ()):
                continue
            for pattern in getattr(transform, "source_patterns", None) or ():
                try:
                    if any(re.search(pattern, key) for key in keys):
                        return True
                except re.error:
                    continue
    return False


def _plan(headers, model):
    """{stack name: (file it goes to, dtype, shape, transposed, [(file, key) per expert and projection])}"""
    found = {}
    for filename, (header, _) in headers.items():
        for key in header:
            match = _KEY.fullmatch(key)
            if match is not None:
                found.setdefault(match["prefix"], {})[int(match["expert"]), match["proj"]] = (filename, key)
    if not found:
        return {}
    live = _live_stacks(model)
    first = next(iter(found.values()))
    if not live or _transformers_stacks_them(model, [key for _, key in list(first.values())[:3]]):
        return {}

    order, plan = list(headers), {}
    for prefix, parts in found.items():
        experts = max(e for e, _ in parts) + 1
        for stack, projs in _STACKS.items():
            sources = [parts.get((e, proj)) for e in range(experts) for proj in projs]
            entries = [headers[s[0]][0][s[1]] for s in sources if s is not None]
            kinds = {(entry["dtype"], tuple(entry["shape"])) for entry in entries}
            if None in sources or len(kinds) != 1 or not {k for k, _ in kinds} <= set(_DTYPES):
                raise RuntimeError(
                    f"Unsloth: cannot write {prefix}.{stack}: its {experts} experts are not all there with one shape "
                    "and one 16-bit or 32-bit dtype. The merged model would load with random experts."
                )
            dtype, (rows, columns) = kinds.pop()
            plain, flipped = (experts, len(projs) * rows, columns), (experts, columns, len(projs) * rows)
            shapes = {shape for shape in (_shape(module, stack) for module in live) if len(shape) == 3}  # offloaded: ()
            if shapes and not shapes & {plain, flipped}:
                raise RuntimeError(f"Unsloth: {prefix}.{stack} would be {plain}, the model has {sorted(shapes)}.")
            transposed = bool(shapes) and plain not in shapes
            if plain == flipped:
                from .packed_experts import stack_rows_are_transposed
                transposed = bool(stack_rows_are_transposed(live[0], stack, "down" if len(projs) == 1 else "gate_up"))
            target = min((s[0] for s in sources), key = order.index)
            plan[f"{prefix}.{stack}"] = (target, dtype, flipped if transposed else plain, transposed, sources)
    return plan


def _copy(source, start, stop, out):
    source.seek(start)
    while start < stop:
        block = source.read(min(_COPY_BYTES, stop - start))
        if not block:
            raise RuntimeError(f"Unsloth: {source.name} is shorter than its header says.")
        out.write(block)
        start += len(block)


def _stacked(header, stacks):
    """(items to write, header, bytes of data) of a file with `header` once `stacks` replaced its per-expert tensors."""
    items = [(key, entry["dtype"], entry["shape"], None) for key, entry in header.items() if not _KEY.fullmatch(key)]
    items += [(name, dtype, shape, (transposed, sources)) for name, (_, dtype, shape, transposed, sources) in stacks]
    out_header, offset = {"__metadata__": {"format": "pt"}}, 0
    for key, dtype, shape, stack in items:
        if stack is None:
            start, stop = header[key]["data_offsets"]
            size = stop - start
        else:
            size = torch.Size(shape).numel() * _DTYPES[dtype].itemsize
        out_header[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    return items, out_header, offset


def stacked_layout(header, model, other_keys = ()):
    """How a shard with `header` looks when its per-expert tensors are written into the stacks right away:
    (header, {tensor: offset of its data}, bytes of data), the file `stack_per_expert_weights` would make of it.

    None when nothing is to be stacked, or not one tensor after the other: transposed stacks, a stack with parts
    among `other_keys` (the other shards), or parts that are missing."""
    header = {key: entry for key, entry in header.items() if key != "__metadata__"}
    prefixes = {match["prefix"] for match in map(_KEY.fullmatch, header) if match is not None}
    if not prefixes or any(key.partition(".experts.")[0] + ".experts" in prefixes for key in other_keys):
        return None
    try:
        plan = _plan({"": (header, 0)}, model)
    except RuntimeError:
        return None
    if not plan or any(transposed for _, _, _, transposed, _ in plan.values()):
        return None
    _, out_header, end = _stacked(header, plan.items())
    offsets = {key: out_header[key]["data_offsets"][0] for key in header if key in out_header}
    for name, (_, _, _, _, sources) in plan.items():
        offset = out_header[name]["data_offsets"][0]
        for _, key in sources:
            offsets[key] = offset
            start, stop = header[key]["data_offsets"]
            offset += stop - start
    return out_header, offsets, end


def shards_left_to_the_second_pass(headers, model):
    """The files of `headers` ({file: its safetensors header, with 16-bit entries}) that cannot take their stacks right away."""
    keys = {name: [key for key in header if _KEY.fullmatch(key)] for name, header in headers.items()}
    some = next((found for found in keys.values() if found), None)
    if some is None or not _live_stacks(model) or _transformers_stacks_them(model, some[:3]):
        return set()
    others = {name: [key for other in headers if other != name for key in headers[other]] for name in headers}
    return {name for name, found in keys.items() if found and stacked_layout(headers[name], model, others[name]) is None}


def _write(save_directory, filename, headers, stacks, handles):
    """`filename` again, with `stacks` instead of the per-expert tensors, in a temporary file beside it."""
    header, _ = headers[filename]
    items, out_header, _ = _stacked(header, stacks)
    encoded = json.dumps(out_header, separators = (",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)

    def position(source):
        source_header, data = headers[source[0]]
        start, stop = source_header[source[1]]["data_offsets"]
        return handles[source[0]], data + start, data + stop

    with tempfile.NamedTemporaryFile(suffix = ".safetensors", dir = os.path.dirname(os.path.join(save_directory, filename)),
                                     delete = False) as out:
        try:
            out.write(len(encoded).to_bytes(8, "little") + encoded)
            for key, dtype, shape, stack in items:
                if stack is None:
                    _copy(*position((filename, key)), out)
                    continue
                transposed, sources = stack
                if not transposed:
                    for source in sources:  # rows of gate, then rows of up, expert by expert: the stack's own order
                        _copy(*position(source), out)
                    continue
                step = len(sources) // shape[0]
                for e in range(0, len(sources), step):
                    parts = []
                    for source in sources[e : e + step]:
                        handle, start, stop = position(source)
                        handle.seek(start)
                        rows = headers[source[0]][0][source[1]]["shape"]
                        parts.append(torch.frombuffer(bytearray(handle.read(stop - start)), dtype = _DTYPES[dtype]).view(rows))
                    out.write(torch.cat(parts).t().contiguous().view(torch.uint8).numpy().tobytes())
        except BaseException:
            out.close()
            os.remove(out.name)
            raise
    os.chmod(out.name, stat.S_IMODE(os.stat(os.path.join(save_directory, filename)).st_mode))
    return out.name


def _update_index(save_directory, plan):
    path = os.path.join(save_directory, "model.safetensors.index.json")
    if not os.path.isfile(path):
        return
    with open(path) as f:
        index = json.load(f)
    index["weight_map"] = {key: name for key, name in index["weight_map"].items() if not _KEY.fullmatch(key)}
    index["weight_map"].update({name: item[0] for name, item in plan.items()})
    with open(path + ".tmp", "w") as f:
        json.dump(index, f, indent = 2)
    os.replace(path + ".tmp", path)


def stack_per_expert_weights(save_directory, filenames, model):
    """Rewrite the shards `filenames` of a 16-bit save so that per-expert tensors are the stacks `model` loads.

    Does nothing when the model reads per-expert names itself. Bytes are copied, so it needs almost no RAM, and disk
    for one more shard. Returns {filename: its keys} of the rewritten shards."""
    headers = {f: _header(os.path.join(save_directory, f)) for f in filenames
               if os.path.exists(os.path.join(save_directory, f))}
    plan = _plan(headers, model)
    if not plan:
        return {}
    changed = [f for f in headers if any(_KEY.fullmatch(key) for key in headers[f][0])]
    handles = {}
    try:
        for filename in changed:
            handles[filename] = open(os.path.join(save_directory, filename), "rb")
        for filename in changed:
            stacks = [(name, item) for name, item in plan.items() if item[0] == filename]
            written = _write(save_directory, filename, headers, stacks, handles)
            # A stack goes to the first shard with a part of it, so no later shard reads this one.
            handles.pop(filename).close()
            os.replace(written, os.path.join(save_directory, filename))
    finally:
        for handle in handles.values():
            handle.close()
    _update_index(save_directory, plan)
    return {f: list(_header(os.path.join(save_directory, f))[0]) for f in changed}
