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

import pytest

mx = pytest.importorskip("mlx.core")
if "mlx_simulation" in str(getattr(mx, "__file__", "")):
    pytest.skip("requires real MLX runtime", allow_module_level=True)

import mlx.nn as nn

from unsloth_zoo.mlx.utils import _patch_layer_class_for_gc, _unpatch_layer_class_gc


class _Parent(nn.Module):
    def __call__(self, x):
        return x


class _Child(_Parent):
    def __call__(self, x):
        return x * 2


class _Inherits(_Parent):
    pass


def test_a_subclass_of_a_patched_class_keeps_the_inherited_patch():
    # Patching it again would nest one checkpoint inside the other.
    try:
        _patch_layer_class_for_gc(_Parent)
        _patch_layer_class_for_gc(_Inherits)
        assert "_orig_call" not in _Inherits.__dict__
        assert _Inherits.__call__ is _Parent.__call__
    finally:
        _unpatch_layer_class_gc(_Inherits)
        _unpatch_layer_class_gc(_Parent)
    assert "_orig_call" not in _Parent.__dict__
    assert _Inherits()(mx.array(1.0)).item() == 1.0


def test_unpatching_a_subclass_leaves_its_patched_parent_alone():
    try:
        _patch_layer_class_for_gc(_Parent)
        patched = _Parent.__call__
        _unpatch_layer_class_gc(_Child)   # never patched: a no-op, not an AttributeError on the parent's marker
        assert _Parent.__call__ is patched and "_orig_call" in _Parent.__dict__
    finally:
        _unpatch_layer_class_gc(_Parent)


def test_plain_module_layers_are_not_patched(capsys):
    own_call = nn.Module.__dict__.get("__call__")
    _patch_layer_class_for_gc(nn.Module)
    assert nn.Module.__dict__.get("__call__") is own_call and "_orig_call" not in nn.Module.__dict__
    assert "plain nn.Module" in capsys.readouterr().out
