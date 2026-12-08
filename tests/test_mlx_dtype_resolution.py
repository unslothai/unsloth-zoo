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


"""MLX from_pretrained: dtype takes torch dtypes and any-case names like the GPU loader, and bad input is a ValueError."""

import pytest


@pytest.fixture(autouse = True, scope = "module")
def _install_mlx_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


@pytest.mark.parametrize("name", ["float16", "Float16", "torch.float16", "FLOAT16"])
def test_names_resolve_in_any_case(name):
    import mlx.core as mx
    from unsloth_zoo.mlx.loader import _mlx_dtype
    assert _mlx_dtype(name) == mx.float16


def test_torch_and_mx_dtypes_resolve():
    import torch
    import mlx.core as mx
    from unsloth_zoo.mlx.loader import _mlx_dtype
    assert _mlx_dtype(torch.bfloat16) == mx.bfloat16
    assert _mlx_dtype(torch.float32) == mx.float32
    assert _mlx_dtype(mx.float16) == mx.float16


@pytest.mark.parametrize("bad", ["bogus", "auto", "bf16", "array", "int8", "float64", "", 3])
def test_unsupported_dtype_is_none(bad):
    from unsloth_zoo.mlx.loader import _mlx_dtype
    assert _mlx_dtype(bad) is None

