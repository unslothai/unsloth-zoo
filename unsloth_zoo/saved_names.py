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
from types import SimpleNamespace

import torch

from .temporary_patches.common import UNSLOTH_ENABLE_LOGGING, logger

__all__ = ["names_transformers_cannot_read"]


def _fresh(model):
    """A new model of this class without data."""
    config = copy.deepcopy(model.config)
    for part in (config, getattr(config, "text_config", None)):
        if part is not None and getattr(part, "quantization_config", None) is not None:
            del part.quantization_config
    with torch.device("meta"):
        return type(model)(config)


def _missing_and_unread(names, fresh):
    """The missing and unexpected keys of from_pretrained, as {name in the model} and {name as loaded: name in the file}."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    transforms = get_model_conversion_mapping(fresh)
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    by_pattern = {pattern: c for c in converters for pattern in c.source_patterns}
    meta, loaded, unread = fresh.state_dict(), set(), {}
    for name in sorted(names):
        renamed, pattern = rename_source_key(name, renamings, converters, fresh.base_model_prefix, meta)
        if renamed not in meta and name in meta:
            renamed, pattern = name, None
        if renamed not in meta:
            unread[renamed] = name
            continue
        loaded.add(renamed)
        if pattern is not None:  # one tensor may be split into several weights
            first, *others = by_pattern[pattern].target_patterns
            loaded.update(renamed.replace(first, other) for other in others)
    for target, source in fresh.all_tied_weights_keys.items():
        if target in loaded or source in loaded:
            loaded.update((target, source))
    own = tuple(name + "." for name, module in fresh.named_modules()
                if type(module).__module__.split(".")[0] in ("unsloth", "unsloth_zoo"))
    missing = {name for name, _ in fresh.named_parameters() if name not in loaded and not name.startswith(own)}
    report = SimpleNamespace(missing_keys = missing, unexpected_keys = set(unread))
    fresh._adjust_missing_and_unexpected_keys(report)  # what the model says may be absent or left over
    return report.missing_keys, {name: unread[name] for name in report.unexpected_keys}


def _same_weight(missing, unread):
    """experts.gate_up_proj and experts.0.gate_proj.weight, or proj.weight and proj.weight_packed. Not proj.bias and
    proj.weight_scale: that bias may never have been in the checkpoint."""
    parent, _, leaf = missing.rpartition(".")
    if not unread.startswith(parent + "."):
        return False
    first, _, rest = unread[len(parent) + 1:].partition(".")
    return first.isdigit() if rest else first.startswith(leaf)


def names_transformers_cannot_read(names, model):
    """(weights that would be random, names in the save that nothing reads) where both are the same weight: it is in the
    save, under a name that Transformers does not know. ([], []) when it cannot be told.

    A part the checkpoint never had, for example a vision tower, has no unread names and is not reported."""
    try:
        if model.is_custom_code():
            return [], []
        missing, unread = _missing_and_unread(names, _fresh(model))
    except Exception as error:  # Transformers 4, or a loader that changed: no check
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: the names of the merged save were not checked ({type(error).__name__}: {error}).")
        return [], []
    by_parent = {}
    for name in missing:
        by_parent.setdefault(name.rpartition(".")[0], []).append(name)
    random, unknown = set(), set()
    for name, in_file in unread.items():
        parts = name.split(".")
        for i in range(1, len(parts)):
            for weight in by_parent.get(".".join(parts[:i]), ()):
                if _same_weight(weight, name):
                    random.add(weight)
                    unknown.add(in_file)
    return sorted(random), sorted(unknown)
