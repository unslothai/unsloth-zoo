# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Temporary patches run inside `import unsloth`, before unsloth wraps torch's SDPA with its ROCm
AOTriton guard: an SDPA reference bound at patch time would skip that guard for the patched forward."""

import ast
import pathlib

import torch
import torch.nn.functional as F

import unsloth_zoo.temporary_patches as temporary_patches
from unsloth_zoo.temporary_patches.sdpa_gqa import make_gqa_sdpa


def test_gqa_sdpa_calls_a_wrapper_installed_after_it(monkeypatch):
    helper = make_gqa_sdpa()  # built at patch time, before the wrapper exists
    stock = F.scaled_dot_product_attention
    calls = []

    def wrapper(*args, **kwargs):
        calls.append(kwargs.get("enable_gqa"))
        return stock(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", wrapper)
    query = torch.randn(1, 4, 3, 8)
    key = value = torch.randn(1, 2, 3, 8)
    out = helper(query, key, value, None, 0.0, True, None, 2)
    assert calls == [True]
    torch.testing.assert_close(out, stock(query, key, value, is_causal = True, enable_gqa = True))


def _is_torch_sdpa(node):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "scaled_dot_product_attention"
        and ast.unparse(node.value) in ("F", "torch.nn.functional", "nn.functional")
    )


def test_no_temporary_patch_binds_torch_sdpa_at_patch_time():
    bound = []
    for path in sorted(pathlib.Path(temporary_patches.__file__).parent.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and _is_torch_sdpa(node.value):
                bound.append(f"{path.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module == "torch.nn.functional" and any(
                alias.name == "scaled_dot_product_attention" for alias in node.names
            ):
                bound.append(f"{path.name}:{node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                defaults = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
                bound += [f"{path.name}:{node.lineno}" for d in defaults if _is_torch_sdpa(d)]
    assert not bound, f"torch SDPA bound at patch time (bypasses a later wrapper): {bound}"
