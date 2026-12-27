# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Fastest tiles of the packed expert products (GGUF, MXFP4, NVFP4, MXFP8) on Radeon RX 9000 cards."""

__all__ = ["rocm_expert_tile", "rocm_tiles_on"]

import os

import torch

from unsloth_zoo.rocm_build import is_rocm_torch

_ARCHS = ("gfx1200", "gfx1201")  # RX 9060 XT; RX 9070, RX 9080 and Radeon AI PRO R9700
_ANY = 1 << 30
# {(format, x @ W^T): ((rows per expert over, up to, (BLOCK_M, packed rows, values, warps, unpacker, columns first), GGUF types), ...)}
# Measured on an R9700; tiles whose kernel spills registers into scratch memory are left out: some gave wrong values or a memory fault.
# Columns first: all columns of one row tile follow each other, so its rows and the expert's weights stay in the L2 cache.
# The unpacker is PAIR_Q4_K for Q4_K and Q5_K, IQ_GROUPS for the other GGUF types, SPLIT for MXFP4. What is absent keeps the general rule.
_TILES = {
    ("gguf", True): (
        (0, 16, (32, 16, 256, 4, 0, 0), ("Q6_K",)),
        (0, 16, (32, 32, 256, 4, 0, 1), ("IQ4_XS",)),
        (0, 16, (32, 32, 256, 4, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (0, 16, (32, 32, 256, 4, 2, 1), ("IQ3_XXS",)),
        (0, 16, (32, 64, 64, 4, 0, 0), ("IQ4_NL", "Q2_0", "Q4_0", "Q5_0", "Q5_1")),
        (0, 16, (32, 64, 64, 4, 2, 0), ("MXFP4",)),
        (0, 16, (32, 128, 64, 4, 0, 1), ("Q8_0",)),
        (0, 16, (32, 128, 256, 8, 1, 0), ("Q4_K", "Q5_K")),
        (16, 32, (32, 32, 256, 4, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (16, 32, (32, 32, 256, 4, 2, 1), ("IQ3_XXS",)),
        (16, 32, (32, 64, 64, 4, 0, 1), ("IQ4_NL", "Q2_0", "Q8_0")),
        (16, 32, (32, 64, 64, 4, 2, 0), ("MXFP4",)),
        (16, 32, (32, 128, 256, 8, 1, 1), ("Q4_K", "Q5_K")),
        (16, 32, (64, 32, 256, 8, 0, 0), ("Q6_K",)),
        (16, 32, (64, 64, 64, 4, 0, 1), ("Q4_0", "Q5_0", "Q5_1")),
        (32, 64, (32, 32, 256, 4, 0, 1), ("IQ4_XS",)),
        (32, 64, (32, 32, 256, 4, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (32, 64, (32, 32, 256, 4, 2, 1), ("IQ3_XXS",)),
        (32, 64, (32, 128, 256, 8, 1, 0), ("Q4_K", "Q5_K")),
        (32, 64, (64, 32, 256, 8, 0, 1), ("Q6_K",)),
        (32, 64, (64, 64, 64, 4, 0, 1), ("IQ4_NL", "Q5_0")),
        (32, 64, (64, 64, 64, 8, 2, 1), ("MXFP4",)),
        (32, 64, (64, 128, 64, 4, 0, 1), ("Q8_0",)),
        (32, 64, (64, 128, 64, 8, 0, 1), ("Q2_0", "Q4_0", "Q5_1")),
        (64, 192, (64, 32, 256, 8, 0, 1), ("IQ4_XS", "Q6_K")),
        (64, 192, (64, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (64, 192, (64, 32, 256, 8, 1, 1), ("Q4_K", "Q5_K")),
        (64, 192, (64, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (64, 192, (64, 64, 64, 4, 0, 1), ("IQ4_NL", "Q5_0")),
        (64, 192, (64, 128, 64, 4, 0, 1), ("Q8_0",)),
        (64, 192, (64, 128, 64, 8, 0, 1), ("Q5_1",)),
        (64, 192, (128, 64, 64, 8, 2, 1), ("MXFP4",)),
        (64, 192, (128, 128, 64, 8, 0, 1), ("Q2_0", "Q4_0")),
        (192, _ANY, (64, 32, 256, 8, 0, 1), ("IQ4_XS", "Q6_K")),
        (192, _ANY, (64, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (192, _ANY, (64, 32, 256, 8, 1, 1), ("Q4_K", "Q5_K")),
        (192, _ANY, (64, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (192, _ANY, (64, 128, 64, 4, 0, 1), ("Q8_0",)),
        (192, _ANY, (128, 64, 64, 8, 0, 1), ("IQ4_NL", "Q5_0", "Q5_1")),
        (192, _ANY, (128, 64, 64, 8, 2, 1), ("MXFP4",)),
        (192, _ANY, (128, 128, 64, 8, 0, 1), ("Q2_0", "Q4_0")),
    ),
    ("gguf", False): (
        (0, 16, (32, 16, 256, 4, 1, 1), ("Q4_K", "Q5_K")),
        (0, 16, (32, 16, 256, 4, 2, 1), ("IQ3_XXS",)),
        (0, 16, (32, 32, 128, 4, 0, 1), ("IQ4_NL", "Q4_0", "Q5_0", "Q5_1", "Q8_0")),
        (0, 16, (32, 32, 128, 4, 2, 1), ("MXFP4",)),
        (0, 16, (32, 32, 256, 4, 0, 1), ("IQ4_XS",)),
        (0, 16, (32, 32, 256, 4, 1, 0), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (16, 32, (32, 16, 256, 4, 1, 0), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (16, 32, (32, 32, 128, 4, 2, 1), ("MXFP4",)),
        (16, 32, (64, 16, 256, 4, 1, 1), ("Q4_K", "Q5_K")),
        (16, 32, (64, 16, 256, 4, 2, 1), ("IQ3_XXS",)),
        (16, 32, (64, 16, 256, 8, 0, 1), ("Q6_K",)),
        (16, 32, (64, 32, 128, 4, 0, 1), ("IQ4_NL", "Q5_0", "Q5_1", "Q8_0")),
        (16, 32, (64, 32, 256, 8, 0, 1), ("IQ4_XS", "Q4_0")),
        (32, 64, (64, 16, 256, 4, 1, 0), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (32, 64, (64, 16, 256, 4, 1, 1), ("Q4_K", "Q5_K")),
        (32, 64, (64, 16, 256, 4, 2, 1), ("IQ3_XXS",)),
        (32, 64, (64, 32, 128, 4, 0, 1), ("IQ4_NL", "Q2_0", "Q5_0", "Q5_1", "Q8_0")),
        (32, 64, (64, 32, 256, 8, 0, 1), ("Q4_0", "Q6_K")),
        (32, 64, (64, 32, 256, 8, 2, 1), ("MXFP4",)),
        (64, 192, (64, 16, 256, 4, 1, 1), ("Q5_K",)),
        (64, 192, (64, 32, 128, 4, 0, 1), ("IQ4_NL", "Q2_0", "Q8_0")),
        (64, 192, (64, 32, 256, 8, 2, 1), ("MXFP4",)),
        (64, 192, (128, 16, 256, 8, 0, 1), ("IQ4_XS", "Q6_K")),
        (64, 192, (128, 16, 256, 8, 1, 1), ("Q4_K",)),
        (64, 192, (128, 32, 128, 8, 0, 1), ("Q4_0", "Q5_0", "Q5_1")),
        (64, 192, (128, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (64, 192, (128, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (192, _ANY, (64, 16, 256, 4, 1, 1), ("Q5_K",)),
        (192, _ANY, (64, 32, 128, 4, 0, 1), ("Q8_0",)),
        (192, _ANY, (128, 16, 256, 8, 0, 1), ("IQ4_XS", "Q6_K")),
        (192, _ANY, (128, 16, 256, 8, 1, 1), ("Q4_K",)),
        (192, _ANY, (128, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (192, _ANY, (128, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (192, _ANY, (256, 32, 64, 8, 0, 1), ("IQ4_NL", "Q2_0", "Q4_0", "Q5_0", "Q5_1")),
        (192, _ANY, (256, 32, 128, 8, 2, 1), ("MXFP4",)),
    ),
    ("mxfp4", True): (
        (0, 16, (16, 128, 128, 4, 1, 0)),
        (16, 32, (64, 128, 64, 8, 0, 1)),
        (32, 64, (64, 128, 64, 8, 0, 1)),
        (64, 192, (64, 128, 64, 8, 0, 1)),
        (192, _ANY, (128, 128, 64, 8, 0, 1)),
    ),
    ("mxfp4", False): (
        (0, 16, (32, 32, 128, 4, 1, 1)),
        (16, 32, (32, 32, 128, 4, 1, 1)),
        (32, 64, (64, 32, 128, 4, 0, 1)),
        (64, 192, (128, 32, 256, 8, 1, 1)),
        (192, _ANY, (256, 32, 128, 8, 1, 1)),
    ),
    ("nvfp4", True): (
        (0, 16, (32, 64, 64, 4, 0, 0)),
        (16, 32, (64, 128, 64, 8, 0, 1)),
        (32, 64, (64, 128, 64, 8, 0, 1)),
        (64, 192, (128, 128, 64, 8, 0, 1)),
        (192, _ANY, (128, 128, 64, 8, 0, 1)),
    ),
    ("nvfp4", False): (
        (0, 16, (32, 32, 256, 4, 0, 1)),
        (16, 32, (64, 32, 128, 4, 0, 1)),
        (32, 64, (64, 32, 128, 4, 0, 1)),
        (64, 192, (128, 32, 128, 4, 0, 1)),
        (192, _ANY, (256, 32, 128, 8, 0, 1)),
    ),
    ("mxfp8", True): (
        (0, 16, (32, 64, 64, 4, 0, 0)),
        (16, 32, (64, 64, 64, 4, 0, 1)),
        (32, 64, (64, 64, 64, 4, 0, 1)),
        (64, 192, (128, 64, 64, 8, 0, 1)),
    ),
    ("mxfp8", False): (
        (0, 16, (32, 32, 128, 4, 0, 1)),
        (16, 32, (64, 32, 128, 4, 0, 1)),
        (32, 64, (64, 32, 128, 4, 0, 1)),
        (64, 192, (128, 32, 128, 8, 0, 1)),
        (192, _ANY, (256, 32, 64, 8, 0, 1)),
    ),
}
_CARD = {}


@torch.compiler.assume_constant_result
def rocm_tiles_on(index):
    """UNSLOTH_ROCM_EXPERT_TILES=0 brings the general rule back."""
    on = _CARD.get(index)
    if on is None:
        on = False
        if is_rocm_torch() and os.environ.get("UNSLOTH_ROCM_EXPERT_TILES", "1").strip().lower() not in ("0", "false", "no", "off"):
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "")
            on = arch.split(":")[0].strip().lower() in _ARCHS
        _CARD[index] = on
    return on


def rocm_expert_tile(index, fmt, rows_per_expert, trans_b, ggml_name = None):
    """(BLOCK_M, packed rows, values, warps, unpacker, columns first) or None: the general rule."""
    if not rocm_tiles_on(index):
        return None
    for over, most, tile, *types in _TILES[fmt, bool(trans_b)]:
        if over < rows_per_expert <= most and (not types or ggml_name in types[0]):
            return tile
    return None
