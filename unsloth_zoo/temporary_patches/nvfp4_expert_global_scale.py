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

"""transformers 5 decodes the MoE experts of a compressed-tensors NVFP4 checkpoint while loading, but leaves out each
expert's weight_global_scale (before 5.24 it does not even read it): the experts come out thousands of times too large,
without an error."""

import functools
import inspect

import torch

from .common import TEMPORARY_PATCHES

__all__ = ["patch_nvfp4_expert_global_scale"]


def _global_scales(input_dict, key):
    """Per-expert global scales of the packed weights `key`; None when they are not NVFP4."""
    packed, scales = input_dict[key], input_dict.get(key.replace("weight_packed", "weight_scale"))
    if scales is None or not len(packed) or packed[0].dtype != torch.uint8 or scales[0].dtype != torch.float8_e4m3fn:
        return None
    found = input_dict.get(key.replace("weight_packed", "weight_global_scale"))
    if found is None or len(found) != len(packed):
        from transformers import __version__

        raise RuntimeError(
            f"Unsloth: transformers {__version__} loads the NVFP4 experts `{key}` without their weight_global_scale, so "
            "the model would be wrong. Update transformers, or load a 16-bit or bitsandbytes 4-bit version of this model."
        )
    return [scale.float().reshape(()) for scale in found]


def _read_global_scales(integration, op):
    """Let the expert converters collect weight_global_scale on a transformers that leaves it in the checkpoint."""
    from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer as Quantizer

    original = getattr(Quantizer, "update_weight_conversions", None)
    if original is None or getattr(original, "_unsloth_global_scale", False):
        return

    def with_global_scale(quantizer, conversion):
        dequantize = next((o for o in getattr(conversion, "operations", None) or () if isinstance(o, op)), None)
        sources = list(getattr(conversion, "_original_source_patterns", None) or ())
        if dequantize is None or any("weight_global_scale" in p for p in sources):
            return conversion
        packed = [p for p in sources if "weight_packed" in p]
        config = quantizer.quantization_config.quantization_config
        experts_scheme = getattr(integration, "get_experts_scheme", lambda c: next(iter(c.config_groups.values())))
        scheme = getattr(dequantize, "scheme", None) or experts_scheme(config)
        if not packed or scheme.weights.type != "float" or scheme.weights.num_bits != 4:
            return conversion
        sources += [p.replace("weight_packed", "weight_global_scale") for p in packed]
        new = type(conversion)(sources, list(conversion._original_target_patterns), operations = conversion.operations)
        for name in ("scope_prefix", "base_model_prefix", "force_cpu"):
            if hasattr(conversion, name):
                setattr(new, name, getattr(conversion, name))
        return new

    @functools.wraps(original)
    def update_weight_conversions(self, *args, **kwargs):
        return [with_global_scale(self, conversion) for conversion in original(self, *args, **kwargs)]

    update_weight_conversions._unsloth_global_scale = True
    Quantizer.update_weight_conversions = update_weight_conversions


def patch_nvfp4_expert_global_scale():
    try:
        from transformers.integrations import compressed_tensors as integration
    except Exception:
        return
    op = getattr(integration, "CompressedTensorsDequantize", None) or getattr(integration, "DecompressExperts", None)
    original = getattr(op, "convert", None)
    if original is None or getattr(original, "_unsloth_global_scale", False):
        return
    try:
        if "global_scale" in inspect.getsource(inspect.unwrap(original)):
            return  # this transformers applies it
    except (OSError, TypeError):
        pass

    @functools.wraps(original)
    def convert(self, input_dict, *args, **kwargs):
        # A key named plain "weight_packed" is one dense layer: compressed-tensors decodes that one right.
        packed = [k for k in input_dict if k.rstrip("$").endswith(".weight_packed")] if isinstance(input_dict, dict) else ()
        scales = {key: found for key in packed if (found := _global_scales(input_dict, key)) is not None}
        out = original(self, input_dict, *args, **kwargs)
        for key, found in scales.items():
            for expert, scale in zip(out[key], found):
                expert.copy_(expert.float().div_(scale.to(expert.device)))
        return out

    convert._unsloth_global_scale = True
    op.convert = convert
    _read_global_scales(integration, op)


TEMPORARY_PATCHES.append(patch_nvfp4_expert_global_scale)
