# SPDX-License-Identifier: AGPL-3.0-only
"""Keeps exec namespaces complete."""

from __future__ import annotations

import ast
import importlib


_LOSS_MODULES = ("unsloth_zoo.loss_utils", "unsloth_zoo.fused_losses", "unsloth_zoo.compiler")


def fused_loss_header_names() -> dict:
    from unsloth_zoo import compiler

    names = {}
    for node in ast.walk(ast.parse(compiler._disabled_sdpa_code)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(_LOSS_MODULES):
            module = importlib.import_module(node.module)
            for alias in node.names:
                names[alias.asname or alias.name] = getattr(module, alias.name)
    if "unsloth_fused_ce_loss" not in names:
        raise AssertionError("the compiled header no longer imports unsloth_fused_ce_loss")
    return names
