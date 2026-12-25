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

import functools
import json

# Absolute: the CPU backend loads this file alone, outside its package.
from unsloth_zoo.fp8_expert_stacks import decode_fp8_expert_stacks, fp8_expert_stacks

from .common import TEMPORARY_PATCHES

__all__ = ["patch_unscaled_fp8_guard"]

_SCALES = (".weight_scale", ".weight_scale_inv")


def _tails(name):
    parts = name.split(".")
    return {".".join(parts[i:]) for i in range(len(parts) - 1)}


def _all_ones(file, key):
    from safetensors import safe_open

    with safe_open(file, framework = "pt", device = "cpu") as f:
        return bool((f.get_tensor(key).float() == 1).all())


def _unscaled_fp8_weight(unexpected, checkpoint_files):
    unexpected = set(unexpected or ())
    bases = {key[: -len(s)] for key in unexpected for s in _SCALES if key.endswith(s)}
    # A weight the model does not use either (an MTP layer) is no error.
    bases = {base for base in bases if base + ".weight" not in unexpected}
    if not bases:
        return None
    stored = {}
    for file in checkpoint_files or ():
        if str(file).endswith(".safetensors"):
            with open(file, "rb") as f:
                header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            stored.update({key: (file, info.get("dtype")) for key, info in header.items()})
    # The model may name a weight with another prefix than the checkpoint; a name the checkpoint has is taken as is.
    renamed = {base for base in bases if base + ".weight" not in stored}
    for key, (_, dtype) in stored.items():
        if not key.endswith(".weight") or not str(dtype).startswith("F8_") or key in unexpected:
            continue
        base = key[: -len(".weight")]
        if base in bases or any(base in _tails(b) or b in _tails(base) for b in renamed):
            scale = next((base + s for s in _SCALES if base + s in stored), None)
            if scale is None or not _all_ones(stored[scale][0], scale):
                return key
    return None


def _refuse_unscaled_fp8(model, unexpected, checkpoint_files):
    key = _unscaled_fp8_weight(unexpected, checkpoint_files)
    if key is None:
        return
    from transformers import __version__

    name = getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__
    raise RuntimeError(
        f"Unsloth: `{name}` stores FP8 weights such as `{key}`, but transformers {__version__} loaded them without their "
        "scales, so the model would be wrong. If it is an NVIDIA ModelOpt FP8 checkpoint, it needs transformers 5 on a GPU. "
        "Else load a 16-bit or bitsandbytes 4-bit version of this model."
    )


def patch_unscaled_fp8_guard():
    from transformers.modeling_utils import PreTrainedModel

    raw = PreTrainedModel.__dict__.get("_load_pretrained_model")
    original = getattr(raw, "__func__", raw)
    if original is None or getattr(original, "_unsloth_fp8_guard", False):
        return

    def load(run, model, state_dict = None, checkpoint_files = None, *args, **kwargs):
        stacks = fp8_expert_stacks(model, checkpoint_files) if state_dict is None else None
        with decode_fp8_expert_stacks(stacks):
            result = run(model, state_dict, checkpoint_files, *args, **kwargs)
        # transformers 5: (loading info, ...); 4.x: (model, missing, unexpected, ...).
        info = result[0]
        unexpected = info.unexpected_keys if hasattr(info, "unexpected_keys") else result[2]
        if stacks is not None:
            # transformers 4 takes the names of a sharded checkpoint from its index, so it still lists the scales.
            unexpected = [key for key in unexpected if key not in stacks.scales] + stacks.unread()
        _refuse_unscaled_fp8(model, unexpected, checkpoint_files)
        return result

    if isinstance(raw, classmethod):
        @functools.wraps(original)
        def _load_pretrained_model(cls, *args, **kwargs):
            return load(functools.partial(original, cls), *args, **kwargs)
        patched = classmethod(_load_pretrained_model)
    else:
        @functools.wraps(original)
        def _load_pretrained_model(*args, **kwargs):
            return load(original, *args, **kwargs)
        patched = staticmethod(_load_pretrained_model)
    _load_pretrained_model._unsloth_fp8_guard = True
    PreTrainedModel._load_pretrained_model = patched


TEMPORARY_PATCHES.append(patch_unscaled_fp8_guard)
