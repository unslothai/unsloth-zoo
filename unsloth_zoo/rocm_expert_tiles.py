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

"""Fastest tiles of the packed expert products (GGUF, MXFP4, NVFP4, MXFP8) on Radeon RX 9000 and R9700 cards."""

__all__ = ["KERNEL_MAX_ROWS", "rocm_expert_tile", "rocm_tiles_on"]

import os

import torch

from unsloth_zoo.rocm_build import is_rocm_torch

_ARCHS = ("gfx1200", "gfx1201")  # RX 9060 XT; Radeon AI PRO R9700 and the RX 9070 series. Other cards are not measured
_GGUF_ARCHS = ("gfx1151",)  # Radeon 8060S / 8050S (Ryzen AI Max): the GGUF tiles only
_R9700_ONLY = ("mxfp8", "IQ1_M", "IQ2_S", "IQ3_S", "Q2_K", "Q3_K", "Q4_1", "TQ1_0", "TQ2_0")  # not timed on the RX 9060 XT
# Slower than the general rule on a Radeon 8060S: (GGUF type, x @ W^T, rows per expert over).
_SLOWER_8060S = {("Q3_K", False, 8), ("Q8_0", True, 32), ("Q8_0", True, 64), ("Q8_0", True, 192), ("Q2_0", True, 64), ("Q2_0", True, 192), ("IQ4_XS", True, 32)}
_ANY = 1 << 30
# MXFP4, NVFP4 and MXFP8 safetensors: from this many rows per expert the stack is unpacked first. At 384 rows the kernels took 0.3 to
# 0.85 of that time, at 768 up to 1.2.
KERNEL_MAX_ROWS = 512
# {(format, x @ W^T): ((rows per expert over, up to, (BLOCK_M, packed rows, values, warps, unpacker, columns first), GGUF types), ...)}
# Measured on an R9700 and checked on an RX 9060 XT: no size got slower there; tiles whose kernel spills registers into scratch memory are left out.
# Columns first: all columns of one row tile follow each other, so its rows and the expert's weights stay in the L2 cache.
# The unpacker is PAIR_Q4_K for Q4_K and Q5_K, IQ_GROUPS for the other GGUF types (MXFP4: 4 reads words), SPLIT for MXFP4 safetensors. What is absent keeps the general rule.
_TILES = {
    ("gguf", True): (
        (0, 16, (16, 64, 64, 4, 0, 0), ("Q4_1",)),
        (0, 16, (32, 16, 256, 4, 0, 0), ("Q6_K",)),
        (0, 16, (32, 16, 256, 8, 0, 1), ("IQ1_M",)),
        (0, 16, (32, 32, 256, 4, 1, 1), ("IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S")),
        (0, 16, (32, 32, 256, 4, 2, 1), ("IQ3_XXS",)),
        (0, 16, (32, 64, 64, 4, 0, 0), ("IQ4_NL", "Q2_0", "Q4_0", "Q5_0", "Q5_1")),
        (0, 16, (32, 64, 64, 4, 4, 0), ("MXFP4",)),
        (0, 16, (32, 128, 64, 4, 0, 1), ("Q8_0",)),
        (0, 16, (32, 128, 256, 8, 1, 0), ("Q4_K", "Q5_K")),
        (16, 32, (32, 16, 256, 8, 0, 1), ("IQ1_M",)),
        (16, 32, (32, 32, 256, 4, 1, 0), ("IQ2_S", "IQ3_S")),
        (16, 32, (32, 32, 256, 4, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (16, 32, (32, 32, 256, 4, 2, 1), ("IQ3_XXS",)),
        (16, 32, (32, 64, 64, 4, 0, 1), ("IQ4_NL", "Q2_0", "Q8_0")),
        (16, 32, (32, 64, 64, 4, 4, 0), ("MXFP4",)),
        (16, 32, (32, 128, 256, 8, 1, 1), ("Q4_K", "Q5_K")),
        (16, 32, (64, 32, 256, 8, 0, 1), ("Q3_K",)),
        (16, 32, (64, 64, 64, 4, 0, 1), ("Q4_0", "Q5_0", "Q5_1")),
        (16, 32, (64, 128, 64, 8, 0, 1), ("Q4_1",)),
        (32, 64, (32, 16, 256, 8, 0, 1), ("IQ1_M",)),
        (32, 64, (32, 32, 256, 4, 0, 1), ("IQ4_XS",)),
        (32, 64, (32, 32, 256, 4, 1, 0), ("IQ2_S", "IQ3_S")),
        (32, 64, (32, 32, 256, 4, 1, 1), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (32, 64, (32, 32, 256, 4, 2, 1), ("IQ3_XXS",)),
        (32, 64, (32, 128, 256, 8, 1, 0), ("Q4_K", "Q5_K")),
        (32, 64, (64, 32, 256, 8, 0, 1), ("Q3_K", "Q6_K")),
        (32, 64, (64, 64, 64, 4, 0, 1), ("IQ4_NL", "Q5_0")),
        (32, 64, (64, 64, 64, 8, 2, 1), ("MXFP4",)),
        (32, 64, (64, 128, 64, 4, 0, 1), ("Q8_0",)),
        (32, 64, (64, 128, 64, 8, 0, 1), ("Q2_0", "Q4_0", "Q4_1", "Q5_1")),
        (64, 192, (64, 32, 256, 8, 0, 1), ("IQ4_XS", "Q3_K", "Q6_K")),
        (64, 192, (64, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S", "Q4_K", "Q5_K")),
        (64, 192, (64, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (64, 192, (64, 64, 64, 4, 0, 1), ("IQ4_NL", "Q5_0")),
        (64, 192, (64, 128, 64, 4, 0, 1), ("Q8_0",)),
        (64, 192, (64, 128, 64, 8, 0, 1), ("Q5_1",)),
        (64, 192, (128, 64, 64, 4, 0, 1), ("Q4_1",)),
        (64, 192, (128, 64, 64, 8, 2, 1), ("MXFP4",)),
        (64, 192, (128, 128, 64, 8, 0, 1), ("Q2_0", "Q4_0")),
        (192, _ANY, (64, 32, 256, 8, 0, 1), ("IQ4_XS", "Q3_K", "Q6_K")),
        (192, _ANY, (64, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S", "Q4_K", "Q5_K")),
        (192, _ANY, (64, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (192, _ANY, (64, 128, 64, 4, 0, 1), ("Q8_0",)),
        (192, _ANY, (128, 64, 64, 4, 0, 1), ("Q4_1",)),
        (192, _ANY, (128, 64, 64, 8, 0, 1), ("IQ4_NL", "Q5_0", "Q5_1")),
        (192, _ANY, (128, 64, 64, 8, 2, 1), ("MXFP4",)),
        (192, _ANY, (128, 128, 64, 8, 0, 1), ("Q2_0", "Q4_0")),
    ),
    ("gguf", False): (
        (0, 16, (32, 16, 256, 4, 0, 1), ("IQ1_M", "Q2_K")),
        (0, 16, (32, 16, 256, 4, 1, 1), ("Q4_K", "Q5_K")),
        (0, 16, (32, 16, 256, 4, 2, 1), ("IQ3_XXS",)),
        (0, 16, (32, 32, 128, 4, 0, 1), ("IQ4_NL", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0")),
        (0, 16, (32, 32, 128, 4, 4, 1), ("MXFP4",)),
        (8, 16, (32, 32, 256, 4, 0, 0), ("Q3_K",)),
        (0, 16, (32, 32, 256, 4, 1, 0), ("IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S")),
        (16, 32, (32, 16, 256, 4, 0, 1), ("IQ1_M", "Q2_K")),
        (16, 32, (32, 16, 256, 4, 1, 0), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (16, 32, (32, 32, 128, 4, 4, 1), ("MXFP4",)),
        (16, 32, (32, 32, 256, 4, 0, 0), ("Q3_K",)),
        (16, 32, (64, 16, 256, 4, 1, 1), ("IQ2_S", "IQ3_S", "Q4_K", "Q5_K")),
        (16, 32, (64, 16, 256, 4, 2, 1), ("IQ3_XXS",)),
        (16, 32, (64, 32, 128, 4, 0, 1), ("IQ4_NL", "Q4_1", "Q5_0", "Q5_1", "Q8_0")),
        (32, 64, (64, 16, 256, 4, 0, 1), ("Q3_K",)),
        (32, 64, (64, 16, 256, 4, 1, 0), ("IQ1_S", "IQ2_XS", "IQ2_XXS")),
        (32, 64, (64, 16, 256, 4, 1, 1), ("IQ2_S", "IQ3_S", "Q4_K", "Q5_K")),
        (32, 64, (64, 16, 256, 4, 2, 1), ("IQ3_XXS",)),
        (32, 64, (64, 16, 256, 8, 0, 1), ("IQ1_M", "Q2_K")),
        (32, 64, (64, 32, 128, 4, 0, 1), ("IQ4_NL", "Q2_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0")),
        (32, 64, (64, 32, 256, 8, 0, 1), ("Q4_0",)),
        (32, 64, (64, 32, 256, 8, 4, 1), ("MXFP4",)),
        (64, 192, (64, 32, 128, 4, 0, 1), ("Q4_1",)),
        (64, 192, (64, 16, 256, 4, 1, 1), ("Q5_K",)),
        (64, 192, (64, 16, 256, 8, 0, 1), ("Q2_K",)),
        (64, 192, (64, 32, 128, 4, 0, 1), ("IQ4_NL", "Q2_0", "Q8_0")),
        (64, 192, (64, 32, 256, 8, 4, 1), ("MXFP4",)),
        (64, 192, (128, 16, 256, 8, 0, 1), ("IQ1_M", "IQ4_XS", "Q3_K", "Q6_K")),
        (64, 192, (128, 16, 256, 8, 1, 1), ("Q4_K",)),
        (64, 192, (128, 32, 128, 8, 0, 1), ("Q4_0", "Q5_0", "Q5_1")),
        (64, 192, (128, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S")),
        (64, 192, (128, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (192, _ANY, (64, 16, 256, 4, 1, 1), ("Q5_K",)),
        (192, _ANY, (64, 16, 256, 8, 0, 1), ("Q2_K",)),
        (192, _ANY, (64, 32, 128, 4, 0, 1), ("Q8_0",)),
        (192, _ANY, (128, 16, 256, 8, 0, 1), ("IQ1_M", "IQ4_XS", "Q3_K", "Q6_K")),
        (192, _ANY, (128, 16, 256, 8, 1, 1), ("Q4_K",)),
        (192, _ANY, (128, 32, 256, 8, 1, 1), ("IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S")),
        (192, _ANY, (128, 32, 256, 8, 2, 1), ("IQ3_XXS",)),
        (192, _ANY, (256, 32, 64, 8, 0, 1), ("IQ4_NL", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1")),
        (192, _ANY, (256, 32, 128, 8, 2, 1), ("MXFP4",)),
    ),
    ("mxfp4", True): (
        (16, 32, (64, 128, 64, 8, 0, 1)),
        (32, 64, (64, 128, 64, 8, 0, 1)),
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
def rocm_tiles_on(index, name = None):
    """name: a format or GGUF type that this card must have been timed with. UNSLOTH_ROCM_EXPERT_TILES=0 brings the general rule back."""
    on = _card(index)
    return on not in (False, "gfx1151") and not (on == "gfx1200" and name in _R9700_ONLY)


@torch.compiler.assume_constant_result
def _card(index):
    on = _CARD.get(index)
    if on is None:
        on = False
        if is_rocm_torch() and os.environ.get("UNSLOTH_ROCM_EXPERT_TILES", "1").strip().lower() not in ("0", "false", "no", "off"):
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "")
            arch = arch.split(":")[0].strip().lower()
            on = arch if arch in _ARCHS + _GGUF_ARCHS else False
        _CARD[index] = on
    return on


def rocm_expert_tile(index, fmt, rows_per_expert, trans_b, ggml_name = None):
    """(BLOCK_M, packed rows, values, warps, unpacker, columns first) or None: the general rule."""
    gfx1151 = fmt == "gguf" and _card(index) == "gfx1151"
    if not gfx1151 and not rocm_tiles_on(index, ggml_name or fmt):
        return None
    for over, most, tile, *types in _TILES[fmt, bool(trans_b)]:
        if over < rows_per_expert <= most and (not types or ggml_name in types[0]):
            if gfx1151 and (ggml_name, bool(trans_b), over) in _SLOWER_8060S:
                return None
            if gfx1151 and ggml_name == "MXFP4":
                # Triton's kernels on this chip multiply bf16 numbers below 2^-126 as zero, and the bf16 unpackers (2, 4) start from such numbers.
                tile = (*tile[:4], tile[4] - 1, tile[5])
            return tile
    return None
