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


"""Image lengths of a packed vision batch, read back from the GPU (a full wait) once per forward: `cu_seqlens` is one tensor
for every vision layer and the checkpoint replay, so its lengths are kept for as long as its storage lives."""

__all__ = ["vision_lengths", "read_vision_lengths_once", "clear_vision_lengths"]

import os
import re

import torch
from torch.multiprocessing.reductions import StorageWeakRef

ENABLED = os.environ.get("UNSLOTH_VISION_LENGTHS_ONCE", "1").strip().lower() not in ("0", "false", "no", "off")
STATS = {"read": 0, "kept": 0}
# At most two live tensors per forward (full and window attention), times a few models or replicas.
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
        # The weak reference keeps cdata from being reused; detach() shares the version counter, inference tensors have none.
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


# Both statements in one match: a transformers that puts anything between them keeps its own read.
_SPLIT = re.compile(
    r"(?P<head>\b(?P<lengths>\w+) = (?P<cu>\w+)\[1:\] - (?P=cu)\[:-1\]\s*\n\s*\w+ = \[\s*torch\.split\((?P<tensor>\w+), )"
    r"(?P=lengths)\.tolist\(\)(?=, dim ?= ?2\)\s+for (?P=tensor) in )"
)
_IMPORT = "from unsloth_zoo.vision_lengths import vision_lengths as _unsloth_vision_lengths\n"


def read_vision_lengths_once(source):
    """Rewrite `torch.split(tensor, lengths.tolist(), dim=2) for tensor in (...)` of a vision attention's source."""
    new, count = _SPLIT.subn(r"\g<head>_unsloth_vision_lengths(\g<cu>, \g<lengths>)", source)
    return _IMPORT + new if count else source
