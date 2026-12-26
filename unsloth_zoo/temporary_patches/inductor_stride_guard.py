# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Backport of pytorch/pytorch 190965 (fixed in torch 2.14)."""

import inspect

__all__ = ["patch_inductor_stride_guard"]


def _needs_patch(fn):
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        return False
    return "left % right" in source


def patch_inductor_stride_guard():
    try:
        import sympy
        from torch._inductor import ir
        from torch._inductor.virtualized import V
        from torch.utils._sympy.functions import Mod
    except Exception:
        return False

    layout = getattr(ir, "Layout", None)
    original = getattr(layout, "_stride_expr_ge_or_false", None) if layout is not None else None
    if original is None:
        return False
    if getattr(original, "_unsloth_stride_guard", False):
        return True
    if not _needs_patch(original):
        return False

    def _stride_expr_ge_or_false(left, right):
        sizevars = V.graph.sizevars
        if sizevars.guard_or_false(sympy.Eq(right, 0)):
            return True
        if sizevars.guard_or_false(sympy.Eq(left, 0)):
            return False
        return (
            sizevars.guard_or_false(sympy.Ge(left, right))
            or sizevars.statically_known_multiple_of(left, right)
            or sizevars.guard_or_false(sympy.Eq(Mod(left, right), 0))
        )

    _stride_expr_ge_or_false._unsloth_stride_guard = True
    _stride_expr_ge_or_false.__doc__ = original.__doc__
    layout._stride_expr_ge_or_false = staticmethod(_stride_expr_ge_or_false)
    return True


try:
    patch_inductor_stride_guard()
except Exception:
    pass
