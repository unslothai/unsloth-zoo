# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Avoids mid-session builds by Triton's % 16 specialization"""

__all__ = ["jit_any_alignment"]

try:
    import triton
except Exception:
    triton = None


def jit_any_alignment(*names):
    def wrap(fn):
        if triton is None:
            return fn
        try:
            return triton.jit(fn, do_not_specialize_on_alignment = list(names))
        except TypeError:
            return triton.jit(fn)
    return wrap
