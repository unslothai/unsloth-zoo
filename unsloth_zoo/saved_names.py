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

"""After a merged 16-bit save: does Transformers find the weights of the model under the names in the files?

It only warns about a weight that is not there and leaves it random. This maps the names of the save as its loader does
and compares them with a fresh model without data, so no weight is read."""

import copy

import torch

from .temporary_patches.common import UNSLOTH_ENABLE_LOGGING, logger

__all__ = ["names_transformers_cannot_read"]


def _fresh(model):
    """The parameters of a new model of this class without data, less the modules Unsloth replaces with its own layout."""
    config = copy.deepcopy(model.config)
    for part in (config, getattr(config, "text_config", None)):
        if part is not None and getattr(part, "quantization_config", None) is not None:
            del part.quantization_config
    with torch.device("meta"):
        fresh = type(model)(config)
    own = tuple(name + "." for name, module in fresh.named_modules()
                if type(module).__module__.split(".")[0] in ("unsloth", "unsloth_zoo"))
    tied = set(getattr(fresh, "all_tied_weights_keys", None) or getattr(fresh, "_tied_weights_keys", None) or ())
    return fresh, {name for name, _ in fresh.named_parameters() if not (own and name.startswith(own)) and name not in tied}


def _as_loaded(names, fresh, expected):
    """{name in the file: name in the model}, as from_pretrained maps them."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    transforms = get_model_conversion_mapping(fresh)
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    meta, prefix, mapped = fresh.state_dict(), fresh.base_model_prefix, {}
    for name in sorted(names):
        renamed, _ = rename_source_key(name, renamings, converters, prefix, meta)
        if renamed not in meta and name in meta:
            renamed = name
        mapped[name] = renamed
    return mapped


def names_transformers_cannot_read(names, model):
    """(weights that would be random, names in the save that nothing reads) for modules where both occur: the weights
    are in the save, under names that Transformers does not know. ([], []) when it cannot be told.

    A part the checkpoint never had, for example a vision tower, has no unread names and is not reported."""
    try:
        fresh, expected = _fresh(model)
        mapped = _as_loaded(names, fresh, expected)
    except Exception as error:  # Transformers 4, remote code, or a loader that changed: no check
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: the names of the merged save were not checked ({type(error).__name__}: {error}).")
        return [], []
    known = expected | set(fresh.state_dict())
    missing = expected - set(mapped.values())
    unread = [name for name, target in mapped.items() if target not in known]
    if not missing or not unread:
        return [], []
    # experts.gate_up_proj is missing and experts.0.gate_proj.weight is not read: the same module, "...experts".
    parents = {name.rpartition(".")[0] for name in missing}
    found = {}
    for name in unread:
        parts = mapped[name].split(".")
        for i in range(len(parts) - 1, 0, -1):
            parent = ".".join(parts[:i])
            if parent in parents:
                found.setdefault(parent, []).append(name)
                break
    return (sorted(n for n in missing if n.rpartition(".")[0] in found),
            sorted(name for unread_names in found.values() for name in unread_names))
