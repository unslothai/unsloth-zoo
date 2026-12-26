# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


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

