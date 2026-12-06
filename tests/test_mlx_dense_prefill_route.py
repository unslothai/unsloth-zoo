import pytest

mx = pytest.importorskip("mlx.core")


def test_a_one_row_call_skips_the_nax_check(monkeypatch):
    """A decode step's one-row projections leave the dense prefill route on their shape alone, before the NAX check
    (which reads the environment): it ran once per projection per decoded token, about 0.7 ms of host time per token
    on a 35B MoE, and its answer cannot change what a one-row call does."""
    import mlx.nn as nn
    from unsloth_zoo.mlx import attention, inference

    def refuse():
        raise AssertionError("a one-row call consulted the NAX check")

    monkeypatch.setattr(attention, "_stock_runs_nax", refuse)
    linear = nn.QuantizedLinear(512, 256, bias = False, group_size = 64, bits = 4)
    for shape in ((1, 1, 512), (1, 512)):
        assert inference._dense_prefill_qmm(linear, mx.zeros(shape, dtype = mx.bfloat16), None) is None
    with pytest.raises(AssertionError, match = "consulted"):
        inference._dense_prefill_qmm(linear, mx.zeros((1, 4, 512), dtype = mx.bfloat16), None)
