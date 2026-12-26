# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

mx = pytest.importorskip("mlx.core")


def test_a_one_row_call_skips_the_nax_check(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    # The torch shim cannot run the row-count check.
    if mlx_is_simulated():
        pytest.skip(reason = "needs real MLX: under the torch shim x.size is a method")
    import mlx.nn as nn
    from unsloth_zoo.mlx import attention, inference

    def refuse():
        raise AssertionError("a one-row call consulted the NAX check")

    monkeypatch.setattr(attention, "_stock_runs_nax", refuse)
    monkeypatch.setattr(inference, "_DENSE_QMM_DISPATCH_MLX", (mx.__version__,))
    linear = nn.QuantizedLinear(512, 256, bias = False, group_size = 64, bits = 4)
    for shape in ((1, 1, 512), (1, 512)):
        assert inference._dense_prefill_qmm(linear, mx.zeros(shape, dtype = mx.bfloat16), None) is None
    with pytest.raises(AssertionError, match = "consulted"):
        inference._dense_prefill_qmm(linear, mx.zeros((1, 4, 512), dtype = mx.bfloat16), None)
