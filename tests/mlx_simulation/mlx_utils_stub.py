# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Torch-backed mlx.utils tree functions with dotted string keys."""

from __future__ import annotations

import sys
import types
from typing import Any


def _is_dict_like(x):
    return isinstance(x, dict)


def _is_list_like(x):
    return isinstance(x, (list, tuple))


def tree_flatten(tree, prefix: str = "", is_leaf=None) -> list[tuple[str, Any]]:
    if is_leaf is not None and is_leaf(tree):
        return [(prefix, tree)]
    if _is_dict_like(tree):
        out = []
        for k, v in tree.items():
            sub_prefix = f"{prefix}.{k}" if prefix else str(k)
            out.extend(tree_flatten(v, prefix=sub_prefix, is_leaf=is_leaf))
        return out
    if _is_list_like(tree):
        out = []
        for i, v in enumerate(tree):
            sub_prefix = f"{prefix}.{i}" if prefix else str(i)
            out.extend(tree_flatten(v, prefix=sub_prefix, is_leaf=is_leaf))
        return out
    return [(prefix, tree)]


def tree_unflatten(items: list[tuple[str, Any]]) -> Any:
    if not items:
        return {}
    out: dict = {}
    for path, value in items:
        parts = path.split(".") if path else []
        cur = out
        for i, part in enumerate(parts[:-1]):
            if part not in cur:
                cur[part] = {}
            cur = cur[part]
        if parts:
            cur[parts[-1]] = value
    return _maybe_listify(out)


def _maybe_listify(node):
    if isinstance(node, dict):
        keys = list(node.keys())
        all_int = bool(keys) and all(isinstance(k, str) and k.isdigit() for k in keys)
        if all_int:
            sorted_keys = sorted(keys, key=int)
            return [_maybe_listify(node[k]) for k in sorted_keys]
        return {k: _maybe_listify(v) for k, v in node.items()}
    return node


def tree_map(fn, tree, *rest, is_leaf=None):
    if is_leaf is not None and is_leaf(tree):
        return fn(tree, *rest)
    if _is_dict_like(tree):
        return {k: tree_map(fn, v,
                            *(r[k] if isinstance(r, dict) else r for r in rest),
                            is_leaf=is_leaf)
                for k, v in tree.items()}
    if _is_list_like(tree):
        return type(tree)(
            tree_map(fn, v,
                     *(r[i] if isinstance(r, (list, tuple)) else r for r in rest),
                     is_leaf=is_leaf)
            for i, v in enumerate(tree)
        )
    return fn(tree, *rest)


def tree_map_with_path(fn, tree, prefix: str = "", is_leaf=None):
    if is_leaf is not None and is_leaf(tree):
        return fn(prefix, tree)
    if _is_dict_like(tree):
        return {k: tree_map_with_path(fn, v,
                                      prefix=f"{prefix}.{k}" if prefix else str(k),
                                      is_leaf=is_leaf)
                for k, v in tree.items()}
    if _is_list_like(tree):
        return type(tree)(
            tree_map_with_path(fn, v,
                               prefix=f"{prefix}.{i}" if prefix else str(i),
                               is_leaf=is_leaf)
            for i, v in enumerate(tree)
        )
    return fn(prefix, tree)


def tree_reduce(fn, tree, init, is_leaf=None):
    leaves = [v for _, v in tree_flatten(tree, is_leaf=is_leaf)]
    acc = init
    for v in leaves:
        acc = fn(acc, v)
    return acc


def tree_merge(a, b, merge_fn=None):
    out = {}
    for k in set(a) | set(b):
        if k in a and k in b:
            if isinstance(a[k], dict) and isinstance(b[k], dict):
                out[k] = tree_merge(a[k], b[k], merge_fn=merge_fn)
            elif merge_fn is not None:
                out[k] = merge_fn(a[k], b[k])
            else:
                out[k] = b[k]
        elif k in a:
            out[k] = a[k]
        else:
            out[k] = b[k]
    return out


def inject_into_sys_modules():
    this = sys.modules[__name__]
    sys.modules["mlx.utils"] = this
    if "mlx" in sys.modules:
        setattr(sys.modules["mlx"], "utils", this)
