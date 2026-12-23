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

"""Stops a load that copied FP8 codes into plain layers and left their scales unused: such a model is silently wrong."""

import functools
import json

from .common import TEMPORARY_PATCHES

__all__ = ["patch_unscaled_fp8_guard"]

_SCALES = (".weight_scale", ".weight_scale_inv")


def _tails(name):
    parts = name.split(".")
    return {".".join(parts[i:]) for i in range(len(parts) - 1)}


def _unscaled_fp8_weight(unexpected, checkpoint_files):
    """A stored FP8 weight that was loaded while its scale was not, or None."""
    unexpected = set(unexpected or ())
    bases = {key[: -len(s)] for key in unexpected for s in _SCALES if key.endswith(s)}
    # A weight the model does not use either (an MTP layer) is no error.
    bases = {base for base in bases if base + ".weight" not in unexpected}
    if not bases:
        return None
    for file in checkpoint_files or ():
        if not str(file).endswith(".safetensors"):
            continue
        with open(file, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        for key, info in header.items():
            if key.endswith(".weight") and str(info.get("dtype", "")).startswith("F8_"):
                base = key[: -len(".weight")]
                # The model may name it with another prefix than the checkpoint.
                if base in bases or any(base in _tails(b) or b in _tails(base) for b in bases):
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
        "scales, so the model would be wrong. NVIDIA ModelOpt FP8 checkpoints need transformers 5 on a GPU. Update "
        "transformers, or load a 16-bit or bitsandbytes 4-bit version of this model."
    )


def patch_unscaled_fp8_guard():
    from transformers.modeling_utils import PreTrainedModel

    raw = PreTrainedModel.__dict__.get("_load_pretrained_model")
    original = getattr(raw, "__func__", raw)
    if original is None or getattr(original, "_unsloth_fp8_guard", False):
        return

    def checked(result, model, state_dict = None, checkpoint_files = None, *args, **kwargs):
        # transformers 5: (loading info, ...); 4.x: (model, missing, unexpected, ...).
        info = result[0]
        unexpected = info.unexpected_keys if hasattr(info, "unexpected_keys") else result[2]
        _refuse_unscaled_fp8(model, unexpected, checkpoint_files)
        return result

    if isinstance(raw, classmethod):
        @functools.wraps(original)
        def _load_pretrained_model(cls, *args, **kwargs):
            return checked(original(cls, *args, **kwargs), *args, **kwargs)
        patched = classmethod(_load_pretrained_model)
    else:
        @functools.wraps(original)
        def _load_pretrained_model(*args, **kwargs):
            return checked(original(*args, **kwargs), *args, **kwargs)
        patched = staticmethod(_load_pretrained_model)
    _load_pretrained_model._unsloth_fp8_guard = True
    PreTrainedModel._load_pretrained_model = patched
pass


TEMPORARY_PATCHES.append(patch_unscaled_fp8_guard)
