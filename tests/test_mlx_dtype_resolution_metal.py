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


"""MLX from_pretrained on real MLX: a bad dtype is the intended ValueError, not a TypeError from mx.Dtype.__eq__."""

import pytest

try:
    import mlx.core  # noqa: F401
except Exception:
    pytest.skip("mlx is not installed: these tests need real MLX", allow_module_level = True)
from mlx_simulation import mlx_is_simulated  # noqa: E402

# The dtype check runs before any Metal work, so real MLX on CPU (no Metal device) exercises it too.
pytestmark = pytest.mark.skipif(mlx_is_simulated(), reason = "requires real MLX, not the simulation shim")


def test_real_mlx_bad_dtype_is_a_value_error(tmp_path):
    from unsloth_zoo.mlx.loader import FastMLXModel
    with pytest.raises(ValueError, match = "Unsupported dtype"):
        FastMLXModel.from_pretrained(str(tmp_path), dtype = "bogus", load_in_4bit = False)


def test_real_mlx_torch_dtype_auto_is_not_rejected(tmp_path):
    from unsloth_zoo.mlx.loader import FastMLXModel
    with pytest.raises(Exception) as error:  # the empty folder fails later, past the dtype check
        FastMLXModel.from_pretrained(str(tmp_path), torch_dtype = "auto", load_in_4bit = False)
    assert "Unsupported dtype" not in str(error.value)
