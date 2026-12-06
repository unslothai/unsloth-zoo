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
# The torch shim (tests/mlx_simulation) hands back torch tensors, whose .size is a method, so the route's row
# count check cannot see a one-row call there; the ordering under test needs real MLX arrays.
pytestmark = pytest.mark.skipif(
    "mlx_simulation" in (getattr(mx, "__file__", "") or ""),
    reason = "needs a real mlx install (Apple Silicon, or Linux mlx[cpu]); the torch shim has no MLX array semantics",
)


def test_a_one_row_call_skips_the_nax_check(monkeypatch):
    """One-row (decode) calls leave the route on shape alone, before the per-call NAX check."""
    import mlx.nn as nn
    from unsloth_zoo.mlx import attention, inference

    def refuse():
        raise AssertionError("a one-row call consulted the NAX check")

    monkeypatch.setattr(attention, "_stock_runs_nax", refuse)
    # The four-row control reaches the NAX check only on a release the route dispatches for.
    monkeypatch.setattr(inference, "_DENSE_QMM_DISPATCH_MLX", (mx.__version__,))
    linear = nn.QuantizedLinear(512, 256, bias = False, group_size = 64, bits = 4)
    for shape in ((1, 1, 512), (1, 512)):
        assert inference._dense_prefill_qmm(linear, mx.zeros(shape, dtype = mx.bfloat16), None) is None
    with pytest.raises(AssertionError, match = "consulted"):
        inference._dense_prefill_qmm(linear, mx.zeros((1, 4, 512), dtype = mx.bfloat16), None)
