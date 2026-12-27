# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import torch


def dequantize_affine(w: torch.Tensor,
                      scales: torch.Tensor,
                      biases: torch.Tensor | None,
                      group_size: int,
                      bits: int,
                      dtype: torch.dtype | None = None) -> torch.Tensor:
    if bits not in (2, 3, 4, 6, 8):
        raise NotImplementedError(
            f"mlx-shim quant: bits={bits} not implemented (need 2, 3, 4, 6, or 8)."
        )
    elements_per_word = 32 // bits
    if elements_per_word * bits != 32:
        raise NotImplementedError(
            f"mlx-shim quant: bits={bits} packing layout not implemented "
            f"(packing requires bits dividing 32 evenly)."
        )
    mask = (1 << bits) - 1
    shifts = torch.arange(elements_per_word, device=w.device, dtype=torch.int64) * bits

    # Element 0 is in each word's lowest bits.
    unpacked = (w.to(torch.int64).unsqueeze(-1) >> shifts) & mask
    unpacked = unpacked.reshape(*w.shape[:-1], -1)

    *prefix, n_total = unpacked.shape
    n_groups = scales.shape[-1] if scales.ndim == w.ndim else n_total // group_size
    if n_total != n_groups * group_size:
        raise ValueError(
            f"mlx-shim quant: unpacked length {n_total} not divisible by "
            f"group_size {group_size} (n_groups={n_groups})."
        )
    grouped = unpacked.reshape(*prefix, n_groups, group_size).to(scales.dtype)
    out = grouped * scales.unsqueeze(-1)
    if biases is not None:
        out = out + biases.unsqueeze(-1)
    out = out.reshape(*prefix, n_total)
    if dtype is not None:
        out = out.to(dtype)
    return out
