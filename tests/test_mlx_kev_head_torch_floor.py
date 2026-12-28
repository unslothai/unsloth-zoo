# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""decision.py imports mlx, so ast reads it."""

import ast
import types
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "mlx" / "decision.py"


def _tree():
    return ast.parse(SOURCE.read_text(encoding = "utf-8"))


def _guard():
    tree = _tree()
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_require_safe_torch_load"), None)
    assert node is not None, "decision.py has no torch version guard for head.pt"
    namespace = {}
    exec(compile(ast.Module(body = [node], type_ignores = []), str(SOURCE), "exec"), namespace)
    return namespace["_require_safe_torch_load"]


def _kev_init_calls():
    tree = _tree()
    kev = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_KevModel")
    init = next(n for n in kev.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    return [ast.unparse(n.func) for n in ast.walk(init) if isinstance(n, ast.Call)]


@pytest.mark.parametrize("version", ["2.5.1", "2.4.0+cpu", "1.13.1"])
def test_old_torch_refused(version):
    with pytest.raises(ValueError, match = "cannot load one safely"):
        _guard()(types.SimpleNamespace(__version__ = version), Path("head.pt"))


@pytest.mark.parametrize("version", ["2.6.0", "2.6.0a0+git1", "2.9.1+cu128", "2.15.0"])
def test_safe_torch_allowed(version):
    _guard()(types.SimpleNamespace(__version__ = version), Path("head.pt"))


def test_guard_runs_before_torch_load():
    calls = _kev_init_calls()
    assert "_require_safe_torch_load" in calls
    assert calls.index("_require_safe_torch_load") < calls.index("torch.load")
