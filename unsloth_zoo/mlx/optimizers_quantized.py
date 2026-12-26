# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""8-bit Adam/AdamW first moment; v stays unquantized because quantized v goes NaN."""

import mlx.core as mx
import mlx.optimizers as optim

__all__ = [
    "QuantizedMomentAdam",
    "QuantizedMomentAdamW",
    "DEFAULT_GROUP_SIZE",
    "DEFAULT_BITS",
    "SUPPORTED_GROUP_SIZES",
    "MIN_QUANTIZE_SIZE",
    "unpack_quantized_moments",
    "state_has_quantized_moments",
    "announce_quantized_optimizer",
]

DEFAULT_GROUP_SIZE = 64
DEFAULT_BITS = 8
SUPPORTED_GROUP_SIZES = (32, 64, 128)
# Matches the bitsandbytes min_8bit_size default.
MIN_QUANTIZE_SIZE = 4096
_ANNOUNCED = set()


def _as_int(value, name):
    """`int()` truncates, so `bits=8.9` would pass as 8."""
    if isinstance(value, bool) or int(value) != value:
        raise ValueError(f"Unsloth: {name} must be an integer, got {value!r}.")
    return int(value)


class _QuantizedFirstMomentMixin:

    def _init_quantization(self, group_size, bits):
        # Instance attributes, not optimizer state, which holds arrays only.
        bits = _as_int(bits, "bits")
        if bits != DEFAULT_BITS:
            raise ValueError(
                f"Unsloth: quantized optimizer state supports bits={DEFAULT_BITS} "
                f"only, got bits={bits}. Optimizer moments are quantization-"
                "sensitive (affine 8-bit quantization of the second moment already "
                "diverges to NaN), so narrower widths are rejected until measured."
            )
        group_size = _as_int(group_size, "group_size")
        if group_size not in SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"Unsloth: quantized optimizer state supports group_size in "
                f"{SUPPORTED_GROUP_SIZES}, got group_size={group_size}."
            )
        self.group_size = group_size
        self.bits = bits

    def is_quantizable(self, parameter):
        """By element count, not shape: flat moments fit 3-D expert stacks and LoRA_B."""
        return (
            parameter.size >= MIN_QUANTIZE_SIZE
            and parameter.size % self.group_size == 0
        )

    def _pack(self, moment):
        return mx.quantize(
            moment.reshape(1, -1), group_size=self.group_size, bits=self.bits,
        )

    def _unpack(self, packed, shape):
        """Also reads checkpoints from the earlier per-row layout: the triple carries its own shape."""
        moment = mx.dequantize(
            *packed, group_size=self.group_size, bits=self.bits,
        )
        return moment.reshape(shape)

    def init_single(self, parameter, state):
        super().init_single(parameter, state)
        if self.is_quantizable(parameter):
            state["m"] = self._pack(state["m"])

    def apply_single(self, gradient, parameter, state):
        packed = state["m"]
        # mx.quantize and tree_unflatten both give a list.
        if isinstance(packed, (tuple, list)):
            moment = self._unpack(packed, parameter.shape)
            # Dequantization misses exact zero; where v == 0 the residue would be divided by eps alone.
            state["m"] = mx.where(state["v"] == 0, mx.zeros_like(moment), moment)
        updated = super().apply_single(gradient, parameter, state)
        # A checkpoint written by plain AdamW arrives unpacked and must not stay that way.
        if self.is_quantizable(parameter):
            state["m"] = self._pack(state["m"])
        return updated


class QuantizedMomentAdam(_QuantizedFirstMomentMixin, optim.Adam):

    def __init__(
        self,
        learning_rate,
        betas = [0.9, 0.999],
        eps = 1e-8,
        bias_correction = False,
        group_size = DEFAULT_GROUP_SIZE,
        bits = DEFAULT_BITS,
    ):
        super().__init__(
            learning_rate = learning_rate,
            betas = betas,
            eps = eps,
            bias_correction = bias_correction,
        )
        self._init_quantization(group_size, bits)


class QuantizedMomentAdamW(_QuantizedFirstMomentMixin, optim.AdamW):

    def __init__(
        self,
        learning_rate,
        betas = [0.9, 0.999],
        eps = 1e-8,
        weight_decay = 0.01,
        bias_correction = False,
        group_size = DEFAULT_GROUP_SIZE,
        bits = DEFAULT_BITS,
    ):
        super().__init__(
            learning_rate = learning_rate,
            betas = betas,
            eps = eps,
            weight_decay = weight_decay,
            bias_correction = bias_correction,
        )
        self._init_quantization(group_size, bits)


def describe_quantized_optimizer(optimizer_name, group_size = DEFAULT_GROUP_SIZE):
    return (
        f"Unsloth: {optimizer_name} on MLX quantizes Adam's first moment to 8-bit "
        f"(group_size={group_size}); the second moment is unquantized."
    )


def announce_quantized_optimizer(
    optimizer_name, group_size = DEFAULT_GROUP_SIZE, enabled = True,
):
    if not enabled or optimizer_name in _ANNOUNCED:
        return False
    _ANNOUNCED.add(optimizer_name)
    print(describe_quantized_optimizer(optimizer_name, group_size))
    return True


def unpack_quantized_moments(state, group_size = DEFAULT_GROUP_SIZE, bits = DEFAULT_BITS):
    """Lets a quantized checkpoint load into plain optim.Adam/AdamW, whose `b1 * m` fails on a list."""
    if isinstance(state, dict):
        out = {}
        for key, value in state.items():
            if key == "m" and isinstance(value, (tuple, list)) and len(value) == 3:
                moment = mx.dequantize(*value, group_size = group_size, bits = bits)
                second = state.get("v")
                # v carries the shape a flat-packed moment must regain before the v == 0 mask lines up.
                if isinstance(second, mx.array) and second.size == moment.size:
                    moment = moment.reshape(second.shape)
                    moment = mx.where(second == 0, mx.zeros_like(moment), moment)
                out[key] = moment
            else:
                out[key] = unpack_quantized_moments(value, group_size, bits)
        return out
    if isinstance(state, list):
        return [unpack_quantized_moments(v, group_size, bits) for v in state]
    return state


def state_has_quantized_moments(state):
    if isinstance(state, dict):
        return any(
            (key == "m" and isinstance(value, (tuple, list)) and len(value) == 3)
            or state_has_quantized_moments(value)
            for key, value in state.items()
        )
    if isinstance(state, list):
        return any(state_has_quantized_moments(v) for v in state)
    return False
