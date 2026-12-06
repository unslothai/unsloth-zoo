import pytest

mx = pytest.importorskip("mlx.core")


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
