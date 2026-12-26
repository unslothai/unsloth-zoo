# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest

try:
    import mlx.core  # noqa: F401
except Exception:
    pytest.skip("mlx is not installed: these tests need real MLX", allow_module_level = True)
from mlx_simulation import mlx_is_simulated  # noqa: E402

pytestmark = pytest.mark.skipif(mlx_is_simulated(), reason = "requires real MLX, not the simulation shim")


def test_real_mlx_bad_dtype_is_a_value_error(tmp_path):
    from unsloth_zoo.mlx.loader import FastMLXModel
    with pytest.raises(ValueError, match = "Unsupported dtype"):
        FastMLXModel.from_pretrained(str(tmp_path), dtype = "bogus", load_in_4bit = False)


def test_real_mlx_torch_dtype_auto_is_not_rejected(tmp_path):
    from unsloth_zoo.mlx.loader import FastMLXModel
    with pytest.raises(Exception) as error:  # past the dtype check
        FastMLXModel.from_pretrained(str(tmp_path), torch_dtype = "auto", load_in_4bit = False)
    assert "Unsupported dtype" not in str(error.value)
