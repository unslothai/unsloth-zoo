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


"""Image lengths of a packed vision batch, read back from the GPU once instead of three times per attention call.

transformers splits q, k and v per image with `torch.split(tensor, lengths.tolist(), dim=2)`, in every vision layer and again
in the checkpoint replay. Each read waits until the GPU has finished everything queued. `cu_seqlens` is one tensor for the
whole forward, so its lengths are kept for as long as that tensor's memory lives."""

__all__ = ["vision_lengths", "read_vision_lengths_once", "clear_vision_lengths"]

import os
import re

import torch
from torch.multiprocessing.reductions import StorageWeakRef

ENABLED = os.environ.get("UNSLOTH_VISION_LENGTHS_ONCE", "1").strip().lower() not in ("0", "false", "no", "off")
STATS = {"read": 0, "kept": 0}
# Two live tensors per forward at most (full and window attention, Qwen2.5-VL), a few models or replicas at a time.
_KEEP = 8
_KEPT = []
_NO_WAIT = ("cpu",)


def clear_vision_lengths():
    _KEPT.clear()


def vision_lengths(cu_seqlens, lengths):
    """lengths.tolist(), where lengths = cu_seqlens[1:] - cu_seqlens[:-1]."""
    if torch.compiler.is_compiling() or not ENABLED or type(cu_seqlens) is not torch.Tensor or cu_seqlens.device.type in _NO_WAIT:
        return lengths.tolist()
    try:
        storage = StorageWeakRef(cu_seqlens.untyped_storage())
        # A weak reference keeps the storage's identity from being reused. The version counter (shared with detach(), so
        # the checkpoint replay matches) changes on any write in place; inference tensors have none.
        key = (
            storage.cdata, cu_seqlens.storage_offset(), tuple(cu_seqlens.shape), tuple(cu_seqlens.stride()),
            cu_seqlens.dtype, None if cu_seqlens.is_inference() else cu_seqlens._version,
        )
    except (RuntimeError, NotImplementedError):  # wrapped tensors (functorch, fake) have no storage
        return lengths.tolist()
    for kept_storage, kept_key, kept in tuple(_KEPT):
        if kept_key == key and not kept_storage.expired():
            STATS["kept"] += 1
            return list(kept)
    out = lengths.tolist()
    STATS["read"] += 1
    _KEPT[:] = [entry for entry in _KEPT if not entry[0].expired()][-(_KEEP - 1):] + [(storage, key, tuple(out))]
    return out


_LENGTHS = re.compile(r"^[ \t]*(?P<lengths>\w+) = (?P<cu>\w+)\[1:\] - (?P=cu)\[:-1\][ \t]*$", re.MULTILINE)
_IMPORT = "from unsloth_zoo.vision_lengths import vision_lengths as _unsloth_vision_lengths\n"


def read_vision_lengths_once(source):
    """Rewrite `torch.split(tensor, lengths.tolist(), dim=2) for tensor in (...)` of a vision attention's source."""
    if "_unsloth_vision_lengths(" in source:
        return source
    new = source
    for match in _LENGTHS.finditer(source):
        lengths, cu = match.group("lengths"), match.group("cu")
        new = re.sub(
            rf"torch\.split\((\w+), {lengths}\.tolist\(\), dim ?= ?2\)(\s+for \1 in )",
            rf"torch.split(\1, _unsloth_vision_lengths({cu}, {lengths}), dim=2)\2", new,
        )
    return source if new == source else _IMPORT + new
