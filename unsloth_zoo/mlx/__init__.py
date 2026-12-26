# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# Lazy-load MLX

from .runtime import is_mlx_available

__all__ = [
    "is_mlx_available",
]
