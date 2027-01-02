# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Quantized-KV attention over a dequantized copy, against the runtime's own path, on real Metal."""

from __future__ import annotations

import functools
import inspect
import itertools
import math
import sys

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

# The mlx_simulation shim makes importorskip succeed, so also skip when mlx is simulated.
from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip(
        "needs real MLX: these compare a fused Metal kernel against the "
        "runtime's own path, and the shim implements neither",
        allow_module_level = True,
    )

from unsloth_zoo.mlx import attention, nax
from unsloth_zoo.mlx.attention import (
    _PATCH_FLAG,
    _PATCH_TARGETS,
    _assert_rounding_close,
    _fp32_prefill,
    _probe_cases,
    dequantized_sdpa,
    dequantizing_is_smaller,
    fast_prefill_attention,
    fast_prefill_supported,
    grouped_prefill_attention,
    grouped_prefill_supported,
    forced_padding_row_bytes,
    fused_kernel_exists,
    install_fused_attention,
    install_quantized_attention,
    invariant_attention_available,
    runtime_fuses,
    invariant_attention_supported,
    draft_attention_supported,
    probe_draft_attention,
    probe_invariant_attention,
    probe_fast_prefill,
    probe_grouped_prefill,
    probe_index_scores,
    probe_simd_prefill,
    quantized_sdpa_over,
    score_and_select_blocks,
    score_and_select_supported,
    select_blocks,
    simd_prefill_attention,
    simd_prefill_supported,
    split_attention,
    split_attention_supported,
    tree_attention_matches,
    tree_attention_supported,
)

GS = 64
# bf16 rounding in a different order meets at ~1.5e-2; a wrong operand, scale or mask at 1e-1.
MAX_DIVERGENCE = 3e-2


def _quant(shape, bits, group_size=GS, dtype=mx.bfloat16, seed=0):
    mx.random.seed(seed)
    return mx.quantize(mx.random.normal(shape).astype(dtype), group_size, bits)


def _cache(B, HKV, S, D, bits, group_size=GS, dtype=mx.bfloat16, Dv=None, value_dtype=None):
    q = (_quant((B, HKV, S, D), bits, group_size, dtype),
         _quant((B, HKV, S, Dv or D), bits, group_size, value_dtype or dtype, seed=100))
    mx.eval(q)
    return q


def _queries(B, HQ, L, D, dtype=mx.bfloat16, seed=1):
    mx.random.seed(seed)
    return mx.random.normal((B, HQ, L, D)).astype(dtype)


def _divergence(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.max(mx.abs(a - b)) / mx.maximum(mx.max(mx.abs(a)), 1e-6)).item()


def _runtime(name):
    return pytest.importorskip(f"{name}.models.base").quantized_scaled_dot_product_attention


def _peak(call):
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    out = call()
    mx.eval(out)
    peak = mx.get_peak_memory() - base
    del out
    mx.synchronize()
    mx.clear_cache()
    return peak


# `last`: the last query count on the runtime's path; a row costs its bf16 width plus packing.
@pytest.mark.parametrize("HQ,HKV,D,Dv,bits,query_dtype,last", [
    (32, 8, 128, 128, 4, mx.bfloat16, 82),
    (32, 8, 128, 128, 8, mx.bfloat16, 98),
    (8, 8, 128, 128, 4, mx.bfloat16, 328),
    (16, 2, 64, 64, 4, mx.bfloat16, 20),     # the narrowest head dim with a fused kernel
    (32, 8, 128, 128, 4, mx.float16, 73),    # both sides at float32, with the result
])
def test_the_query_count_against_the_cache_geometry_decides_the_route(HQ, HKV, D, Dv, bits,
                                                                      query_dtype, last):
    cache = _cache(1, HKV, 512, D, bits, Dv=Dv)
    taken = []

    def unfused(queries, q_keys, q_values, scale, mask, group_size=64, bits=8):
        taken.append(queries.shape[-2])
        return mx.zeros((1, HQ, queries.shape[-2], Dv))

    wrapped = quantized_sdpa_over(unfused)
    for L in (1, last, last + 1):
        queries = _queries(1, HQ, L, D, dtype=query_dtype)
        assert (dequantizing_is_smaller(queries, *cache, GS)
                and fused_kernel_exists(queries, *cache, GS)) is (L > last), L
        mx.eval(wrapped(queries, *cache, D ** -0.5, mask="causal", group_size=GS, bits=bits))
    assert taken == [1, last]


@pytest.mark.parametrize("D,Dv,group_size", [
    (256, 256, 64),   # Gemma-2 and Gemma-3: fused only for long causal or array-masked prefill
    (192, 128, 64),   # MLA-shaped: a latent wider than the values
    (160, 160, 32),   # not a supported head dim at all
    (128, 64, 64),    # values narrower than the keys
])
def test_a_geometry_with_no_fused_kernel_never_leaves_the_runtime(D, Dv, group_size):
    """mlx fuses none of these, so dequantizing on top of its scores is strictly worse."""
    cache = _cache(1, 8, 512, D, 4, group_size, Dv=Dv)
    taken = []

    def unfused(queries, q_keys, q_values, scale, mask, group_size=64, bits=8):
        taken.append(queries.shape[-2])
        return mx.zeros((1, 32, queries.shape[-2], Dv))

    wrapped = quantized_sdpa_over(unfused)
    for L in (16, 1024, 65536):
        queries = _queries(1, 32, L, D)
        assert fused_kernel_exists(queries, *cache, group_size) is False, L
        mx.eval(wrapped(queries, *cache, D ** -0.5, "causal", group_size=group_size, bits=4))
    assert taken == [16, 1024, 65536]
    # and the guard is what declined it: on bytes alone the deepest call would have dequantized.
    assert dequantizing_is_smaller(_queries(1, 32, 65536, D), *cache, group_size) is True


def test_an_absent_sink_still_fuses_and_a_sink_stays_on_the_runtime():
    """mlx-vlm 0.8.4 passes `sinks` on every call; only a real sink logit has no fused equivalent."""
    cache, taken = _cache(1, 8, 512, 128, 4), []

    def unfused(queries, q_keys, q_values, scale, mask, group_size=64, bits=8, sinks=None):
        taken.append(sinks)
        return mx.zeros(queries.shape)

    wrapped, queries = quantized_sdpa_over(unfused), _queries(1, 32, 83, 128)
    sink = mx.zeros((32,), mx.bfloat16)
    for sinks in (None, sink):
        mx.eval(wrapped(queries, *cache, 128 ** -0.5, mask="causal", group_size=GS, bits=4, sinks=sinks))
    assert len(taken) == 1 and taken[0] is sink


@pytest.mark.parametrize("case,expected", [
    ({}, True),
    ({"L": 1023}, True),   # half precision from 512 queries once batch x heads reaches 8
    ({"L": 511}, False),
    ({"L": 1023, "HQ": 4}, False),
    ({"L": 1023, "HQ": 4, "B": 2}, True),   # batch x heads
    ({"L": 1023, "dtype": mx.float32}, False),
    ({"L": 1023, "mask": None}, False),
    ({"S": 1023}, False),   # more queries than keys
    ({"mask": None}, False),
    ({"mask": "bool"}, True),
    ({"mask": "additive"}, True),
    ({"mask": "bool", "L": 1023}, True),
    ({"Dv": 128}, False),
    ({"nax": False}, False),
    ({"nax": False, "L": 2048, "S": 2048}, True),
    ({"nax": False, "L": 2048, "S": 4096}, False),
    ({"nax": False, "L": 2048, "S": 2048, "dtype": mx.float32}, False),
    ({"nax": False, "L": 2048, "S": 2048, "mask": "bool"}, False),
    ({"dtype": mx.float16}, True),
    ({"tf32": 0}, True),
    ({"dtype": mx.float32}, True),
    ({"dtype": mx.float32, "tf32": 0}, False),
    ({"dtype": mx.float32, "qdtype": mx.bfloat16, "tf32": 0}, False),   # the result dtype decides
    ({"dtype": mx.float32, "tf32": -1}, True),
    ({"D": 512, "L": 4096, "S": 4096}, True),
    ({"D": 512, "L": 4096, "S": 4096, "nax": False}, False),
    ({"D": 512, "L": 4096, "S": 4096, "dtype": mx.float32, "tf32": 0}, False),
])
def test_wide_head_prefill_is_fused_where_mlx_fuses_it(monkeypatch, case, expected):
    from unsloth_zoo.mlx import attention, nax

    c = {"L": 1024, "S": 1024, "D": 256, "mask": "causal", "nax": True, "dtype": mx.bfloat16,
         "tf32": 1, **case}
    c.setdefault("Dv", c["D"])
    monkeypatch.setattr(nax, "nax_available", lambda: c["nax"])
    cache = _cache(c.get("B", 1), 2, c["S"], c["D"], 8, dtype=c["dtype"], Dv=c["Dv"])
    queries = _queries(c.get("B", 1), c.get("HQ", 8), c["L"], c["D"], dtype=c.get("qdtype", c["dtype"]))
    mask = {"bool": mx.ones((c["L"], c["S"]), mx.bool_),
            "additive": mx.zeros((c["L"], c["S"]), c["dtype"])}.get(c["mask"], c["mask"])
    with mx.config.scoped_update(MLX_ENABLE_TF32 = c["tf32"]):
        assert fused_kernel_exists(queries, *cache, GS, mask) is expected


def test_head_dim_256_prefill_on_nax_is_the_dequantized_kernel(monkeypatch):
    from unsloth_zoo.mlx import nax

    unfused = _runtime("mlx_lm")
    real_nax = nax.nax_available()
    B, HQ, HKV, S, D, bits = 1, 16, 4, 1280, 256, 8
    cache = _cache(B, HKV, S, D, bits)
    wrapped = quantized_sdpa_over(unfused)
    for L, on_nax, fused in ((511, True, False), (512, True, True), (1024, False, False)):
        monkeypatch.setattr(nax, "nax_available", lambda: on_nax)
        queries = _queries(B, HQ, L, D)
        call = dict(scale=D ** -0.5, mask="causal", group_size=GS, bits=bits)
        expected = unfused(mx.array(queries), *cache, **call)
        actual = wrapped(mx.array(queries), *cache, **call)
        dequantized = dequantized_sdpa(mx.array(queries), *cache, **call)
        mx.eval(expected, actual, dequantized)
        assert mx.array_equal(actual, dequantized if fused else expected).item(), (L, on_nax)
        assert _divergence(expected, actual) < MAX_DIVERGENCE, (L, on_nax)
        if fused and real_nax:   # mlx really fuses it: no scores are materialized
            peak = _peak(lambda: wrapped(queries, *cache, **call))
            assert peak < B * HQ * L * S * 2, peak


@pytest.mark.parametrize("D,Dv,HQ,L,S,mask,min_keys,expected", [
    (512, 512, 32, 1024, 1024, "causal", None, True),
    (512, 512, 16, 1024, 1024, "causal", None, False),
    (512, 512, 32, 1024, 1024, "bool", None, True),
    (512, 512, 32, 1024, 1023, "causal", None, False),
    (512, 512, 64, 1000, 1024, "causal", None, False),
    (512, 512, 30, 1089, 1089, "causal", None, True),   # query blocks round up
    (512, 512, 16, 1, 1024, None, None, True),
    (512, 512, 16, 1, 1023, None, None, "modern"),
    (512, 512, 8, 1, 1024, None, None, "modern"),
    (512, 512, 16, 2, 1024, None, None, False),
    (512, 512, 16, 1, 1024, "bool", None, "modern"),
    (512, 512, 16, 1, 512, None, 512, True),
    (512, 512, 8, 2, 16, "bool", 0, True),
    (96, 64, 8, 16, 512, None, None, True),
    (96, 64, 8, 1, 512, None, None, True),
    (96, 64, 8, 32, 16, "causal", None, False),
    (96, 64, 8, 8, 4, None, None, False),
])
def test_head_dim_512_and_96_64_are_fused_where_mlx_has_a_kernel(monkeypatch, D, Dv, HQ, L, S, mask,
                                                                min_keys, expected):
    from unsloth_zoo.mlx import nax

    monkeypatch.setattr(nax, "nax_available", lambda: True)
    mask = mx.ones((L, S), mx.bool_) if mask == "bool" else mask
    cache = _cache(1, 2, S, D, 8, group_size=32, Dv=Dv)
    if expected == "modern":
        expected = tuple(map(int, mx.__version__.split(".")[:2])) >= (0, 34)
    with mx.config.scoped_update(**({} if min_keys is None else {"MLX_SDPA_D512_MIN_KL": min_keys})):
        assert fused_kernel_exists(_queries(1, HQ, L, D), *cache, 32, mask) is expected


def test_main_vector_dispatch(monkeypatch):
    monkeypatch.setattr(mx, "__version__", "0.34.0.dev")
    monkeypatch.setattr(nax, "_gpu_generation", lambda: 15)
    monkeypatch.setattr(attention, "_stock_runs_nax", lambda: False)
    defaults = []
    monkeypatch.setattr(attention, "mlx_setting", lambda name, value: defaults.append(value) or value)

    def fused(gqa, keys, masked = False, dtype = mx.float16, batch = 1, heads = 1, length = 1, dim = 512):
        return attention._vector_kernel_exists(mx.zeros((batch, heads * gqa, length, dim), dtype),
            (mx.zeros((batch, heads, keys, dim), dtype),), dim, dim, dtype, mx.array(True) if masked else None)

    assert not fused(4, 511) and fused(4, 512, True) and defaults == [-1, -1]
    assert not fused(3, 512) and fused(8, 512, True) and not fused(9, 512)
    assert fused(9, 1535, True) and not fused(9, 1536, True)
    assert fused(20, 1536, batch = 2) and not fused(21, 1536, batch = 2)
    assert not fused(8, 1023, dtype = mx.float32) and fused(8, 1024, dtype = mx.float32)
    assert not fused(8, 1024, True, mx.float32) and not fused(4, 1024, dtype = mx.float32)
    assert not fused(8, 511, heads = 2, length = 2, dim = 192)
    assert not fused(8, 127, heads = 8, length = 2, dim = 192)
    assert not fused(7, 512, heads = 2, length = 2, dim = 192)
    assert not fused(16, 512, heads = 2, dim = 192)
    assert not fused(8, 1024, length = 2, dim = 192)
    assert fused(8, 128, heads = 8, length = 2, dim = 192)
    assert fused(8, 128, True, heads = 2, length = 4, dim = 128)
    assert fused(8, 512, heads = 2, length = 2, dim = 192)
    assert not fused(8, 512, True, heads = 2, length = 2, dim = 192)
    monkeypatch.setattr(nax, "_gpu_generation", lambda: 14)
    assert fused(9, 128, heads = 2, dim = 192) and not fused(8, 128, heads = 2, dim = 192)
    monkeypatch.setattr(attention, "mlx_setting", lambda *args: 513)
    assert not fused(8, 512) and fused(8, 513)
    monkeypatch.setattr(attention, "mlx_setting", lambda name, value: defaults.append(value) or value)
    monkeypatch.setattr(mx, "__version__", "0.33.0")
    assert not fused(9, 128, heads = 2, dim = 192) and not fused(4, 1024) and defaults[-1] == 1024


@pytest.mark.parametrize("D,Dv,HQ,HKV,L,S,mask", [
    (128, 128, 8, 8, 16, 512, None), (192, 192, 8, 8, 16, 512, None), (64, 64, 8, 8, 1, 512, None),
    (256, 256, 8, 2, 16, 512, "causal"), (256, 256, 8, 2, 1024, 1024, "causal"),
    (256, 256, 8, 2, 1024, 1024, "bool"), (256, 256, 8, 2, 2048, 2048, "causal"),
    (512, 512, 32, 4, 1024, 1024, "causal"), (512, 512, 16, 4, 1024, 1024, "causal"),
    (512, 512, 16, 2, 1, 1024, None), (512, 512, 16, 2, 1, 1023, None),
    (96, 64, 8, 8, 16, 512, None), (96, 64, 8, 8, 1, 512, None),
    (96, 64, 8, 8, 32, 16, "causal"), (128, 128, 8, 8, 32, 16, "causal"),
    (128, 128, 8, 8, 8, 4, None),
    (256, 256, 8, 2, 512, 512, "causal"), (256, 256, 8, 2, 768, 768, "bool"), (256, 256, 4, 2, 768, 768, "causal"),
    (256, 256, 8, 2, 511, 511, "causal"), (512, 512, 32, 4, 1024, 1024, "bool"),
    # Split vector rows: 33 to 128 rows of a GQA group, two KV heads (or one on NAX), 128 keys or more, no array mask.
    (128, 128, 32, 2, 4, 512, None), (128, 128, 32, 2, 8, 512, None), (192, 192, 32, 2, 4, 512, None),
    (128, 128, 32, 1, 4, 512, None),
    (128, 128, 32, 2, 4, 100, None), (128, 128, 32, 2, 4, 512, "bool"), (128, 128, 64, 2, 8, 512, None),
])
def test_fused_kernel_exists_matches_what_the_installed_mlx_fuses(monkeypatch, D, Dv, HQ, HKV, L, S,
                                                                  mask):
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising=False)
    _assert_fuses_as_mlx_does(D, Dv, HQ, HKV, L, S, mask)


@pytest.mark.parametrize("tf32", [0, 1])
@pytest.mark.parametrize("HKV", [1, 2])
def test_float32_split_rows_follow_tf32(monkeypatch, tf32, HKV):
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising=False)
    with mx.config.scoped_update(MLX_ENABLE_TF32=tf32):
        _assert_fuses_as_mlx_does(128, 128, 32, HKV, 4, 512, None, mx.float32)


def _assert_fuses_as_mlx_does(D, Dv, HQ, HKV, L, S, mask, dtype=mx.bfloat16):
    """The default call is bit-identical to `force_fused=True` exactly when mlx fuses."""
    q_keys, q_values = _cache(1, HKV, S, D, 8, group_size=32, Dv=Dv, dtype=dtype)
    queries = _queries(1, HQ, L, D, dtype)
    keys, values = (mx.dequantize(*q, group_size=32, bits=8).astype(queries.dtype)
                    for q in (q_keys, q_values))
    mask = mx.random.uniform(shape=(L, S)) > 0.1 if mask == "bool" else mask
    stock = getattr(mx.fast.scaled_dot_product_attention, "__wrapped__",
                    mx.fast.scaled_dot_product_attention)
    sdpa = functools.partial(stock, queries, keys, values, scale=D ** -0.5, mask=mask)
    try:
        fused = mx.array_equal(sdpa(force_fused=True), sdpa()).item()
    except ValueError:
        fused = False
    assert fused_kernel_exists(queries, q_keys, q_values, 32, mask) is fused


@pytest.mark.parametrize("bits,group_size,last", [(4, 64, 82), (8, 64, 98), (2, 32, 76)])
@pytest.mark.parametrize("mask", ["causal", "bool", "additive"])
@pytest.mark.parametrize("runtime", ["mlx_lm", "mlx_vlm"])
def test_matches_the_runtime_path_on_both_sides_of_the_threshold(runtime, mask, bits, group_size,
                                                                 last):
    """mlx_vlm<0.6.5 broadcasts a [B, 1, L, S] mask against 5-D grouped scores only when B is 1."""
    unfused = _runtime(runtime)
    B, HQ, HKV, S, D = (2 if runtime == "mlx_vlm" else 1), 32, 8, 640, 128
    cache = _cache(B, HKV, S, D, bits, group_size)
    wrapped = quantized_sdpa_over(unfused)
    for L, exact in ((last, True), (last + 1, False)):
        queries = _queries(B, HQ, L, D)
        if mask == "causal":
            m = "causal"
        else:
            keep = mx.arange(S - L, S)[:, None] >= mx.arange(S)[None]
            keep = keep & (mx.arange(S)[None] % 7 != 3)
            m = (keep[None, None] if mask == "bool"
                 else mx.where(keep, 0.0, -mx.inf).astype(queries.dtype)[None, None])
        call = dict(scale=D ** -0.5, mask=m, group_size=group_size, bits=bits)
        expected = unfused(mx.array(queries), *cache, **call)
        actual = wrapped(mx.array(queries), *cache, **call)
        mx.eval(expected, actual)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, L
        if exact:
            assert mx.array_equal(actual, expected).item(), L
        else:
            assert _divergence(expected, actual) < MAX_DIVERGENCE, L


@pytest.mark.parametrize("lead,fused", [((), True), ((1,), True), ((2,), False), ((2, 1), True), ((1, 32), True),
                                        ((2, 8), False), ((1, 1, 1), False)])
def test_fused_kernel_refuses_masks_it_would_broadcast_over_other_axes(lead, fused):
    """mlx reads a mask from the right; a runtime may read a 3-D mask's leading axis as batch."""
    B, HQ, L, S = 2, 32, 16, 512
    mask = mx.ones((*lead, L, S), mx.bool_)
    assert fused_kernel_exists(_queries(B, HQ, L, 128), *_cache(B, 8, S, 128, 8, group_size=32), 32, mask) is fused


def test_a_batched_mask_on_a_fusible_wide_head_call_stays_on_the_runtime(monkeypatch):
    """mlx-vlm reads a `[B, L, S]` mask per batch row; mlx's fused kernel would read its leading axis as heads."""
    from unsloth_zoo.mlx import nax

    monkeypatch.setattr(nax, "nax_available", lambda: True)
    unfused = _runtime("mlx_vlm")
    B, HQ, HKV, L, D = 2, 16, 2, 1024, 512
    cache = _cache(B, HKV, L, D, 8, group_size=32)
    queries = _queries(B, HQ, L, D)
    keep = mx.arange(L)[:, None] >= mx.arange(L)[None]
    mask = mx.stack([keep, keep & (mx.arange(L)[None] % 5 != 1)])
    assert fused_kernel_exists(queries, *cache, 32, mask[:, None]) is True   # unambiguous, the same call fuses
    call = dict(scale=D ** -0.5, mask=mask, group_size=32, bits=8)
    expected = unfused(mx.array(queries), *cache, **call)
    actual = quantized_sdpa_over(unfused)(mx.array(queries), *cache, **call)
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("runtime", ["mlx_lm", "mlx_vlm"])
def test_a_batched_mask_the_pinned_runtime_cannot_broadcast(runtime):
    """mlx_lm 0.31.3 and mlx_vlm 0.6.4 raise on this mask, so gate on a float32 reference."""
    unfused = _runtime(runtime)
    B, HQ, HKV, S, L, D, bits = 2, 32, 8, 640, 256, 128, 4
    cache = _cache(B, HKV, S, D, bits)
    queries = _queries(B, HQ, L, D)
    keep = mx.arange(S - L, S)[:, None] >= mx.arange(S)[None]
    rows = mx.arange(B)[:, None, None, None] == 0
    m = mx.broadcast_to(keep, (B, 1, L, S)) & (rows | (mx.arange(S)[None] % 7 != 3))
    call = dict(scale=D ** -0.5, mask=m, group_size=GS, bits=bits)

    assert dequantizing_is_smaller(queries, *cache, GS) is True
    keys = mx.dequantize(*cache[0], group_size=GS, bits=bits).astype(mx.float32)
    values = mx.dequantize(*cache[1], group_size=GS, bits=bits).astype(mx.float32)
    keys, values = mx.repeat(keys, HQ // HKV, 1), mx.repeat(values, HQ // HKV, 1)
    scores = (queries.astype(mx.float32) @ mx.swapaxes(keys, -1, -2)) * D ** -0.5
    expected = mx.softmax(mx.where(m, scores, mx.finfo(mx.float32).min), axis=-1,
                          precise=True) @ values
    actual = quantized_sdpa_over(unfused)(mx.array(queries), *cache, **call)
    mx.eval(expected, actual)
    assert actual.shape == expected.shape
    assert _divergence(expected, actual) < MAX_DIVERGENCE


def test_the_transient_is_one_dequantized_cache_not_the_scores():
    """On the prefix view a real cache hands over, which is compacted first."""
    from mlx_lm.models.cache import QuantizedKVCache

    B, HQ, HKV, S, L, D, bits = 1, 32, 8, 32768 - 100, 2048, 128, 4
    cache = QuantizedKVCache(group_size=GS, bits=bits)
    mx.random.seed(0)
    q_keys, q_values = cache.update_and_fetch(
        mx.random.normal((B, HKV, S, D)).astype(mx.bfloat16),
        mx.random.normal((B, HKV, S, D)).astype(mx.bfloat16))
    queries = _queries(B, HQ, L, D)
    mx.eval(q_keys, q_values, queries)
    assert q_keys[0].shape[2] == S < cache.keys[0].shape[2]

    peak = _peak(lambda: dequantized_sdpa(queries, q_keys, q_values, D ** -0.5, mask="causal",
                                          group_size=GS, bits=bits))
    dequantized = 2 * B * HKV * S * D * 2
    scores = B * HQ * L * S * 2
    assert dequantized < peak < 2 * dequantized < scores, (peak, dequantized, scores)


@pytest.mark.parametrize("query_dtype,key_dtype,value_dtype", [
    (mx.bfloat16, mx.bfloat16, mx.bfloat16),
    (mx.float16, mx.float16, mx.float16),
    (mx.float16, mx.bfloat16, mx.bfloat16),
    (mx.bfloat16, mx.float32, mx.float32),
    (mx.float16, mx.float16, mx.bfloat16),
])
def test_the_result_dtype_is_the_one_the_runtime_returns(query_dtype, key_dtype, value_dtype):
    unfused = _runtime("mlx_lm")
    B, HQ, HKV, S, L, D, bits = 1, 32, 8, 256, 128, 128, 4
    cache = _cache(B, HKV, S, D, bits, dtype=key_dtype, value_dtype=value_dtype)
    queries = _queries(B, HQ, L, D, dtype=query_dtype)
    call = dict(scale=D ** -0.5, mask="causal", group_size=GS, bits=bits)
    expected = unfused(mx.array(queries), *cache, **call)
    actual = dequantized_sdpa(queries, *cache, **call)
    assert actual.dtype == expected.dtype
    assert _divergence(expected, actual) < MAX_DIVERGENCE


@pytest.mark.parametrize("runtime", ["mlx_lm", "mlx_vlm"])
def test_a_fused_call_returns_the_dtype_its_runtime_returns(monkeypatch, runtime):
    """mlx-vlm 0.8.4 casts to the query dtype where a float32 cache widens the scores."""
    import unsloth_zoo.mlx.attention as attention

    unfused = _runtime(runtime)
    monkeypatch.setattr(attention, "runtime_fuses", lambda *args: True)
    monkeypatch.setattr(attention, "dequantizing_is_smaller", lambda *args: True)
    cache, queries = _cache(1, 8, 256, 128, 4, dtype=mx.float32), _queries(1, 32, 128, 128)
    call = dict(scale=128 ** -0.5, mask="causal", group_size=GS, bits=4)
    expected = unfused(mx.array(queries), *cache, **call)
    actual = quantized_sdpa_over(unfused)(queries, *cache, **call)
    assert actual.dtype == expected.dtype
    assert _divergence(expected, actual) < MAX_DIVERGENCE


@pytest.mark.parametrize("mask_dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_an_additive_mask_the_fused_kernel_would_reject_stays_on_the_runtime(mask_dtype):
    """The fused kernel refuses masks that do not promote to its output dtype."""
    unfused = _runtime("mlx_lm")
    B, HQ, HKV, S, L, D, bits = 1, 32, 8, 256, 128, 128, 4
    cache = _cache(B, HKV, S, D, bits)
    queries = _queries(B, HQ, L, D)
    keep = mx.arange(S - L, S)[:, None] >= mx.arange(S)[None]
    m = mx.where(keep, 0.0, -mx.inf).astype(mask_dtype)
    call = dict(scale=D ** -0.5, mask=m, group_size=GS, bits=bits)
    promotes = mask_dtype == mx.bfloat16
    assert fused_kernel_exists(queries, *cache, GS, m) is promotes
    expected = unfused(mx.array(queries), *cache, **call)
    actual = quantized_sdpa_over(unfused)(mx.array(queries), *cache, **call)
    mx.eval(expected, actual)
    assert actual.dtype == expected.dtype, mask_dtype
    assert _divergence(expected, actual) < MAX_DIVERGENCE


def test_an_argument_the_wrapper_predates_goes_to_the_runtime():
    """A future `sinks=` has no fused equivalent, so it must delegate, not be dropped."""
    seen = []

    def unfused(queries, q_keys, q_values, scale, mask=None, group_size=64, bits=8, sinks=None):
        seen.append(sinks)
        return mx.zeros((1, 32, queries.shape[-2], 128), dtype=queries.dtype)

    cache = _cache(1, 8, 512, 128, 4)
    wrapped = quantized_sdpa_over(unfused)
    over_the_tie = _queries(1, 32, 4096, 128)
    assert dequantizing_is_smaller(over_the_tie, *cache, GS) is True
    mx.eval(wrapped(over_the_tie, *cache, 128 ** -0.5, "causal", group_size=GS, bits=4, sinks="S"))
    assert seen == ["S"], "an unknown argument must send the call to the runtime"


def test_installing_the_patch_redirects_both_runtimes():
    pytest.importorskip("mlx_vlm.models.base")
    assert _PATCH_TARGETS == ("mlx_lm.models.base", "mlx_vlm.models.base")
    modules = [sys.modules[path] for path in _PATCH_TARGETS]
    saved = [(m, m.quantized_scaled_dot_product_attention, getattr(m, _PATCH_FLAG, False))
             for m in modules]
    try:
        originals = []
        for module, function, flagged in saved:
            if flagged:
                delattr(module, _PATCH_FLAG)
                function = module.quantized_scaled_dot_product_attention = function.__wrapped__
            originals.append(function)
        assert install_quantized_attention() == _PATCH_TARGETS
        for module, original in zip(modules, originals):
            assert module.quantized_scaled_dot_product_attention.__wrapped__ is original
        assert install_quantized_attention() == ()
        for module, original in zip(modules, originals):
            assert module.quantized_scaled_dot_product_attention.__wrapped__ is original
    finally:
        for module, function, flagged in saved:
            module.quantized_scaled_dot_product_attention = function
            if flagged:
                setattr(module, _PATCH_FLAG, True)
            elif hasattr(module, _PATCH_FLAG):
                delattr(module, _PATCH_FLAG)


@pytest.fixture
def fused_attention():
    stock = mx.fast.scaled_dot_product_attention
    stock = getattr(stock, "__wrapped__", stock)
    mx.fast.scaled_dot_product_attention = stock
    install_fused_attention()
    yield stock
    mx.fast.scaled_dot_product_attention = stock


def _d256_call(L, S, dtype=mx.bfloat16):
    q = mx.random.normal((1, 8, L, 256), key=mx.random.key(0)).astype(dtype)
    k, v = (mx.random.normal((1, 2, S, 256), key=mx.random.key(i)).astype(dtype) for i in (1, 2))
    return q, k, v


def _peak_of(call):
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(call())
    return mx.get_peak_memory() - base


@pytest.mark.parametrize("L,S", [(2048, 2048), (2047, 2558)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_native_window_dispatch_matches_or_improves_fp32(fused_attention, monkeypatch, L, S, dtype):
    from unsloth_zoo.mlx import attention
    if "window_size" not in (fused_attention.__doc__ or "") or not mx.metal.is_available():
        pytest.skip("requires MLX native window support")
    calls = []
    def spy(*args, **kwargs): calls.append(kwargs); return fused_attention(*args, **kwargs)
    spy.__doc__ = fused_attention.__doc__
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", attention.fused_sdpa_over(spy))
    q, k, v = _d256_call(L, S, dtype)
    rows, cols = (mx.arange(L) + S - L)[:, None], mx.arange(S)[None, :]
    mask = (cols <= rows) & (cols > rows - 512)
    ordinary = fused_attention(q, k, v, scale=1.0, mask=mask)
    got = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=attention.WindowMask(mask, 512))
    assert calls[-1]["mask"] == "causal" and calls[-1]["window_size"] == 512 and calls[-1]["force_fused"] is True
    keys, values = (mx.repeat(x.astype(mx.float32), 4, axis=1) for x in (k, v))
    scores = q.astype(mx.float32) @ keys.swapaxes(-1, -2)
    ref = mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1, precise=True) @ values
    for reduce in (mx.max, mx.mean):
        assert reduce(mx.abs(got.astype(mx.float32) - ref)).item() <= reduce(mx.abs(ordinary.astype(mx.float32) - ref)).item()
    last = fused_attention(q[..., -1:, :], k, v, scale=1.0, mask=mask[..., -1:, :])
    trimmed = mx.fast.scaled_dot_product_attention(q[..., -1:, :], k, v, scale=1.0, mask=attention.WindowMask(mask, 512))
    assert calls[-1]["mask"].shape == (1, S) and mx.array_equal(trimmed.view(mx.uint16), last.view(mx.uint16)).item()
    grad = lambda m: mx.grad(lambda x: mx.fast.scaled_dot_product_attention(x, k, v, scale=1.0, mask=m).astype(mx.float32).sum())(q)
    via_window = grad(attention.WindowMask(mask, 512))
    assert calls[-1]["mask"] is mask and mx.array_equal(via_window.view(mx.uint16), grad(mask).view(mx.uint16)).item()
    from unsloth_zoo.mlx import utils
    monkeypatch.setattr(utils, "mlx_training_patches_active", lambda: True)
    mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=attention.WindowMask(mask, 512))
    assert calls[-1]["mask"] is mask
    monkeypatch.setattr(utils, "mlx_training_patches_active", lambda: False)
    monkeypatch.setenv("UNSLOTH_MLX_NATIVE_WINDOW", "0")
    restored = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=attention.WindowMask(mask, 512))
    assert calls[-1]["mask"] is mask and mx.array_equal(restored.view(mx.uint16), ordinary.view(mx.uint16)).item()


@pytest.mark.parametrize("guard", [None, "vision", "padding", "keep", "offset", "training", "old_runtime", "binding",
                                   "wrapped_builder", "sourceless_builder"])
@pytest.mark.parametrize("compiled", [False, True])
def test_native_window_scope_owns_only_causal_unpadded_masks(fused_attention, monkeypatch, guard, compiled):
    from unsloth_zoo.mlx import attention, inference
    from mlx_vlm.models.gemma4.language import Gemma4TextModel, TextConfig, RotatingKVCache, KVCache
    if "window_size" not in (fused_attention.__doc__ or "") or not mx.metal.is_available():
        pytest.skip("requires MLX native window support")
    stock, scope = Gemma4TextModel._make_masks, {}
    if guard == "wrapped_builder":
        monkeypatch.setattr(Gemma4TextModel, "_make_masks", functools.wraps(stock)(lambda *args: stock(*args)))
    elif guard == "sourceless_builder":
        exec("def masks(*args): return stock(*args)", {"stock": stock}, scope)
        monkeypatch.setattr(Gemma4TextModel, "_make_masks", scope["masks"])
    if compiled:
        from unsloth_zoo.mlx import compile as patches
        monkeypatch.setattr(Gemma4TextModel, "_make_masks", Gemma4TextModel._make_masks)
        monkeypatch.setattr(patches, "_PATCHED_ARCHES", set(patches._PATCHED_ARCHES))
        monkeypatch.setattr(patches, "_PATCH_BINDINGS", set(patches._PATCH_BINDINGS))
        patches._install_gemma4_compile_patches()
        monkeypatch.setattr(mx.fast, "_unsloth_safe_sdpa_mask_patch", False, raising=False)
        patches._install_safe_fused_sdpa_mask_patches()
    model = Gemma4TextModel(TextConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=1, num_key_value_heads=1, vocab_size=32, hidden_size_per_layer_input=0,
        num_kv_shared_layers=1, layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention"]))
    model.train(guard == "training")
    cache = [RotatingKVCache(512), KVCache(), RotatingKVCache(512), None]
    if guard in ("padding", "keep", "offset"):
        setattr(cache[2], {"padding": "left_padding", "keep": "keep", "offset": "offset"}[guard], 1)
    if guard == "old_runtime":
        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", lambda *args, **kwargs: fused_attention(*args, **kwargs))
    h, layer_types = mx.zeros((1, 1024, 16)), [type(layer) for layer in model.layers]
    with inference.native_window_attention(model), inference.native_window_attention(model):
        if guard == "binding":
            monkeypatch.setattr(Gemma4TextModel, "_make_masks", lambda *args, **kwargs: [None] * 4)
        masks = model._make_masks(h, cache, mx.zeros((1, 1024), mx.int32) if guard == "vision" else None)
        assert [isinstance(m, attention.WindowMask) for m in masks] == ([True, False, True, True] if guard is None else [False] * 4)
        assert guard != "binding" or masks == [None] * 4
        assert guard is not None or all(m.window == 512 and mx.array_equal(m.original, want).item()
                                        for m, want in zip(masks, stock(model, h, cache)) if isinstance(m, attention.WindowMask))
        assert [type(layer) for layer in model.layers] == layer_types
    assert type(model) is Gemma4TextModel and "_unsloth_window_scopes" not in model.__dict__
    assert [type(layer) for layer in model.layers] == layer_types


@pytest.fixture
def window_spy(fused_attention, monkeypatch):
    from unsloth_zoo.mlx import attention
    if "window_size" not in (fused_attention.__doc__ or "") or not mx.metal.is_available():
        pytest.skip("requires MLX native window support")
    calls = []
    def spy(*args, **kwargs): calls.append(kwargs); return fused_attention(*args, **kwargs)
    spy.__doc__ = fused_attention.__doc__
    fused = attention.fused_sdpa_over(spy)
    setattr(fused, attention._FUSED_PATCH_FLAG, True)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", fused)
    return calls


def _band_prefill(runtime, W=300, rows=1024, D=128, batch=1, before=437, decode_steps=0):
    import importlib
    cache = importlib.import_module(f"{runtime}.models.cache").RotatingKVCache(max_size=W)
    q, k, v, k2, v2 = (mx.random.normal(shape, key=mx.random.key(i)).astype(mx.bfloat16) for i, shape in enumerate(
        [(batch, 4, rows, D), (batch, 1, max(before, 1), D), (batch, 1, max(before, 1), D), (batch, 1, rows, D), (batch, 1, rows, D)]))
    if before:
        cache.update_and_fetch(k, v)
    for i in range(decode_steps):
        cache.update_and_fetch(k[..., i:i + 1, :], v[..., i:i + 1, :])
    mask = cache.make_mask(rows, window_size=W)
    keys, values = cache.update_and_fetch(k2, v2)
    assert mask.shape == (rows, keys.shape[-2]) and keys.shape[-2] == (W - 1 + rows if before else rows)
    return q, keys, values, mask


def _bitwise(a, b):
    return mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


_ACCEPTED_BANDS = {
    "after_an_uneven_first_chunk": {},
    "head_dim_256": {"D": 256},
    "first_chunk_longer_than_the_window": {"before": 0},
    "almost_full_window": {"W": 1023, "before": 0},
    "after_the_ring_wraps": {"decode_steps": 200},
    "window_as_wide_as_the_chunk": {"W": 2048, "rows": 2048, "before": 2048},
    "shorter_last_chunk": {"W": 2048, "rows": 1602, "before": 4096},
    "under_another_threads_training_wrapper": {"rows": 2048, "before": 0},
    "captured_by_a_compiled_closure": {},
    "over_the_safe_mask_wrapper": {},
}


@pytest.mark.parametrize("runtime", ["mlx_vlm", "mlx_lm"])
@pytest.mark.parametrize("case", list(_ACCEPTED_BANDS))
def test_band_masks_take_the_native_window(window_spy, fused_attention, monkeypatch, runtime, case):
    from unsloth_zoo.mlx import utils
    geometry = {"W": 300, **_ACCEPTED_BANDS[case]}
    q, keys, values, mask = _band_prefill(runtime, **geometry)
    W, D = geometry["W"], q.shape[-1]
    call = lambda: mx.fast.scaled_dot_product_attention(q, keys, values, scale=D ** -0.5, mask=mask)
    if case == "under_another_threads_training_wrapper":
        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", utils._wrap_training_sdpa(mx.fast.scaled_dot_product_attention))
    if case == "over_the_safe_mask_wrapper":
        from unsloth_zoo.mlx import attention, compile as patches
        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", mx.fast.scaled_dot_product_attention.__wrapped__)
        monkeypatch.setattr(mx.fast, "_unsloth_safe_sdpa_mask_patch", False, raising=False)
        patches._install_safe_fused_sdpa_mask_patches()
        fused = attention.fused_sdpa_over(mx.fast.scaled_dot_product_attention)
        setattr(fused, attention._FUSED_PATCH_FLAG, True)
        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", fused)
    if case == "captured_by_a_compiled_closure":   # read at trace time; the compiled function keeps that route
        call = functools.partial(mx.compile(lambda x: mx.fast.scaled_dot_product_attention(x, keys, values, scale=D ** -0.5, mask=mask)), q)
    got = call()
    ordinary = fused_attention(q, keys, values, scale=D ** -0.5, mask=mask)
    assert len(window_spy) == 1 and window_spy[0]["mask"] == "causal" and window_spy[0]["window_size"] == W
    scores = (q.astype(mx.float32) * D ** -0.5) @ mx.repeat(keys.astype(mx.float32), 4, axis=1).swapaxes(-1, -2)
    ref = mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1, precise=True) @ mx.repeat(values.astype(mx.float32), 4, axis=1)
    for reduce in (mx.max, mx.mean):
        assert reduce(mx.abs(got.astype(mx.float32) - ref)).item() <= reduce(mx.abs(ordinary.astype(mx.float32) - ref)).item()
    # Bitwise only off nax and at head dim 128: other dims tile the masked kernel differently.
    assert nax.nax_available() or D != 128 or _bitwise(got, ordinary)
    if case == "captured_by_a_compiled_closure":
        assert _bitwise(call(), got) and len(window_spy) == 1


def _edit(index, value):
    def edit(mask):
        mask[index] = value
        return mask
    return edit


_REJECTED_BANDS = {
    "first_allowed_key_cleared": {"mask": _edit((0, 0), False)},
    "middle_allowed_key_cleared": {"mask": _edit((512, 299 + 512), False)},
    "extra_key_before_the_window": {"mask": _edit((512, 0), True)},
    "future_key": {"mask": _edit((0, 1322), True)},
    "no_key_at_all": {"mask": mx.zeros_like},
    "full_causal_mask": {"mask": lambda mask: mx.tril(mx.ones(mask.shape, mx.bool_), k=mask.shape[1] - mask.shape[0])},
    "below_the_row_floor": {"geometry": {"rows": 1023}},
    "head_dim_64": {"geometry": {"D": 64}},
    "batched_left_padded_mask": {"geometry": {"batch": 2}},
    "sinks": {},
    "traced_mask": {},
    "training": {},
    "switched_off": {},
}


@pytest.mark.parametrize("runtime", ["mlx_vlm", "mlx_lm"])
@pytest.mark.parametrize("case", list(_REJECTED_BANDS))
def test_other_masks_keep_the_masked_kernel(window_spy, fused_attention, monkeypatch, runtime, case):
    import importlib
    from unsloth_zoo.mlx import utils
    spec = _REJECTED_BANDS[case]
    q, keys, values, mask = _band_prefill(runtime, **spec.get("geometry", {}))
    D = q.shape[-1]
    mask = spec.get("mask", lambda mask: mask)(mask)
    if case == "batched_left_padded_mask":
        mask = importlib.import_module(f"{runtime}.models.cache").create_causal_mask(
            1024, 299, window_size=300, left_padding=mx.array([0, 3]))
    monkeypatch.setattr(utils, "mlx_training_patches_active", lambda: case == "training")
    if case == "switched_off":
        monkeypatch.setenv("UNSLOTH_MLX_NATIVE_WINDOW", "0")
    extra = {"sinks": mx.zeros((4,), mx.bfloat16)} if case == "sinks" else {}
    def call(sdpa):
        attend = lambda m: sdpa(q, keys, values, scale=D ** -0.5, mask=m, **extra)
        return (mx.compile(attend) if case == "traced_mask" else attend)(mask)
    got = call(mx.fast.scaled_dot_product_attention)
    assert "window_size" not in window_spy[-1]
    if case == "no_key_at_all":
        assert window_spy[-1]["mask"] is mask
    else:
        assert len(window_spy) == 1
    assert _bitwise(got, call(fused_attention))


@pytest.mark.parametrize("case", ["full_causal", "empty", "missing_final_key"])
def test_non_band_endpoints_skip_the_scan(window_spy, monkeypatch, case):
    from mlx_lm.models.cache import create_causal_mask

    q, keys, values, band = _band_prefill("mlx_lm")
    if case == "full_causal":
        mask = create_causal_mask(q.shape[-2], keys.shape[-2] - q.shape[-2])
    else:
        mask = mx.zeros_like(band) if case == "empty" else band
        mask[-1, -1] = False

    def compare(*args, **kwargs):
        pytest.fail("a rejected mask should bypass the full comparison")

    monkeypatch.setattr(mx, "array_equal", compare)
    mx.eval(mx.fast.scaled_dot_product_attention(q, keys, values, scale=128 ** -0.5, mask=mask))
    assert window_spy[-1]["mask"] is mask


def test_editing_a_materialized_mask_rechecks_its_endpoints(window_spy):
    from mlx_lm.models.cache import create_causal_mask

    q, keys, values, band = _band_prefill("mlx_lm")
    causal = create_causal_mask(q.shape[-2], keys.shape[-2] - q.shape[-2])
    mask = mx.stack((causal, ~causal), axis=-1)[..., 0]
    mx.eval(mask)
    call = lambda: mx.fast.scaled_dot_product_attention(q, keys, values, scale=128 ** -0.5, mask=mask)
    call()
    assert window_spy[-1]["mask"] is mask
    mask[:, :] = band
    call()
    assert window_spy[-1]["window_size"] == 300
    mask[-1, 0] = True
    call()
    assert window_spy[-1]["mask"] is mask


def test_a_gradient_through_a_band_keeps_the_masked_kernel(window_spy, fused_attention):
    q, keys, values, mask = _band_prefill("mlx_lm")
    loss = lambda sdpa: lambda q, k, v: (sdpa(q, k, v, scale=128 ** -0.5, mask=mask).astype(mx.float32) ** 2).sum()
    got = mx.grad(loss(mx.fast.scaled_dot_product_attention), argnums=(0, 1, 2))(q, keys, values)
    want = mx.grad(loss(fused_attention), argnums=(0, 1, 2))(q, keys, values)
    assert window_spy[0]["window_size"] == 300 and "window_size" not in window_spy[-1]
    assert all(_bitwise(a, b) for a, b in zip(got, want))


def test_a_mask_wider_than_its_keys_keeps_the_ordinary_error(window_spy):
    q, keys, values, mask = _band_prefill("mlx_lm")
    with pytest.raises(ValueError):
        mx.fast.scaled_dot_product_attention(q, keys[..., 1:, :], values[..., 1:, :], scale=128 ** -0.5, mask=mask)
    assert "window_size" not in window_spy[-1]


def test_window_mask_descriptor_keeps_head_dim_256(window_spy):
    from unsloth_zoo.mlx import attention
    q, k, v = (mx.random.normal((1, 2, 1024, 128), key=mx.random.key(i)).astype(mx.bfloat16) for i in range(3))
    rows, cols = mx.arange(1024)[:, None], mx.arange(1024)[None]
    mask = (cols <= rows) & (cols > rows - 512)
    mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=attention.WindowMask(mask, 512))
    assert window_spy[-1]["mask"] is mask


def test_sliding_prefill_chunks_run_on_the_native_window(window_spy, monkeypatch):
    language = pytest.importorskip("mlx_vlm.models.muse_glimmer.language")
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    model = language.LanguageModel(TextConfig(
        vocab_size=64, hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=1, head_dim=128, sliding_window=256, layer_types=["sliding_attention", "full_attention"]))
    model.set_dtype(mx.bfloat16)
    ids = mx.random.randint(0, 64, (1, 2624), key=mx.random.key(0))

    def prefill(native):
        monkeypatch.setenv("UNSLOTH_MLX_NATIVE_WINDOW", "1" if native else "0")
        window_spy.clear()
        cache = model.make_cache()
        logits = [model(ids[:, start:stop], cache=cache).logits for start, stop in ((0, 1600), (1600, 2624))]
        mx.eval(logits)
        return logits, [call.get("window_size") for call in window_spy]

    (native, windows), (ordinary, none) = prefill(True), prefill(False)
    assert windows.count(256) == 2 and not any(none)
    for got, want in zip(native, ordinary):
        assert nax.nax_available() or mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()
        assert _divergence(got, want) < MAX_DIVERGENCE


def test_sliding_prefill_window_tag_skips_band_window_sync(window_spy, monkeypatch):
    import importlib
    from unsloth_zoo.mlx import attention, inference
    for runtime in ("mlx_vlm", "mlx_lm"):
        mod = importlib.import_module(f"{runtime}.models.cache")
        inference.install_split_verify_masks()
        for dt in (mx.bfloat16, mx.float16):
            q, k0, v0, k1, v1 = (mx.random.normal(s, key=mx.random.key(i)).astype(dt) for i, s in enumerate(
                [(1, 4, 1024, 128), (1, 1, 512, 128), (1, 1, 512, 128), (1, 1, 1024, 128), (1, 1, 1024, 128)]))
            for cache in (mod.RotatingKVCache(max_size=300), mod.KVCache()):
                cache.update_and_fetch(k0, v0)
                mask = cache.make_mask(1024, window_size=300, return_array=False)
                keys, values = cache.update_and_fetch(k1, v1)
                assert isinstance(mask, attention._VerifyWindowMask)
                window_spy.clear()
                with monkeypatch.context() as mp:
                    mp.setattr(attention, "_band_window", lambda *_: pytest.fail("_band_window sync called"))
                    got = mx.fast.scaled_dot_product_attention(q, keys, values, scale=128 ** -0.5, mask=mask)
                want = mx.fast.scaled_dot_product_attention(q, keys, values, scale=128 ** -0.5, mask=mask[:])
                assert window_spy[0]["window_size"] == 300 and _bitwise(got, want)
                mask[-1, 0] = True
                assert mask._unsloth_window is None


def test_safe_sdpa_patch_installed_during_training_survives_its_release(monkeypatch):
    from unsloth_zoo.mlx import compile as patches, utils
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", mx.fast.scaled_dot_product_attention)
    monkeypatch.setattr(mx.fast, "_unsloth_safe_sdpa_mask_patch", False, raising=False)
    utils.acquire_mlx_training_patches()
    try:
        patches._install_safe_fused_sdpa_mask_patches()
        safe = mx.fast.scaled_dot_product_attention
    finally:
        utils.release_mlx_training_patches()
    assert mx.fast.scaled_dot_product_attention is safe
    q = mx.ones((1, 1, 2, 8))
    out = safe(q, q, q, scale=1.0, mask=mx.array([[-mx.inf, -mx.inf], [0.0, 0.0]]))
    assert out[0, 0, 0].tolist() == [0.0] * 8


@pytest.mark.skipif(nax.nax_available(), reason="NAX fuses these chunks by default")
def test_long_head_dim_256_prefill_holds_no_scores_and_stays_close_to_fp32(fused_attention):
    q, k, v = _d256_call(512, 8192)
    mx.eval(q, k, v)
    call = lambda sdpa, *a: sdpa(*a, q, k, v, scale=256 ** -0.5, mask="causal")
    scores = 8 * 512 * 8192 * 2
    assert _peak_of(lambda: call(fused_attention)) >= scores
    assert _peak_of(lambda: call(mx.fast.scaled_dot_product_attention)) < scores / 4
    got = mx.fast.scaled_dot_product_attention(q, k, v, scale=256 ** -0.5, mask="causal")
    want = fused_attention(*(x.astype(mx.float32) for x in (q, k, v)), scale=256 ** -0.5, mask="causal")
    assert mx.abs(got.astype(mx.float32) - want).max().item() <= 0.02 * mx.abs(want).max().item()


@pytest.mark.parametrize("change", ["queries", "keys", "more_queries_than_keys", "float32", "array_mask", "sinks",
                                    "head_dim", "training"])
def test_only_the_measured_call_shape_is_forced(fused_attention, monkeypatch, change):
    from unsloth_zoo.mlx import utils

    monkeypatch.setenv("UNSLOTH_MLX_SPLIT_VERIFY_ATTENTION", "0")
    L, S, dtype, mask = 16, 8192, mx.bfloat16, "causal"
    extra = {}
    if change == "queries":
        L = 15
    elif change == "keys":
        S = 8191
    elif change == "more_queries_than_keys":
        L = 8193
    elif change == "float32":
        dtype = mx.float32
    elif change == "array_mask":
        mask = mx.ones((L, S), dtype=mx.bool_)
    elif change == "sinks":
        extra["sinks"] = mx.zeros((1, 8, 1, 256), dtype=dtype)
    elif change == "training":
        monkeypatch.setattr(utils, "mlx_training_patches_active", lambda: True)
    q, k, v = _d256_call(L, S, dtype)
    if change == "head_dim":
        q, k, v = (x[..., :128] for x in (q, k, v))
    forced = []

    def spy(*a, **kw):
        forced.append(kw.get("force_fused", False))

    from unsloth_zoo.mlx.attention import fused_sdpa_over
    fused_sdpa_over(spy)(q, k, v, scale=1.0, mask=mask, **extra)
    assert forced == [False]
    q, k, v = _d256_call(16, 8192)
    fused_sdpa_over(spy)(q, k, v, scale=1.0, mask="causal")
    assert forced[-1] is (change != "training")


@pytest.mark.parametrize("head_dim, value_dim, on_nax, widths", [
    (256, 256, False, (256, 256)), (256, 256, True, (256, 256)),
    (192, 128, False, (192, 192)), (192, 128, True, (256, 256)),
    (512, 512, True, None), (512, 512, False, None),
    (192, 192, False, None), (192, 192, True, None),
    (128, 128, False, None), (160, 160, False, None),
])
def test_each_width_is_forced_at_the_width_measured_to_help(fused_attention, monkeypatch, head_dim, value_dim, on_nax,
                                                            widths):
    monkeypatch.setenv("UNSLOTH_MLX_SPLIT_VERIFY_ATTENTION", "0")
    monkeypatch.setattr(nax, "nax_available", lambda: on_nax)
    q = mx.zeros((1, 8, 16, head_dim), dtype=mx.bfloat16)
    k = mx.zeros((1, 2, 8192, head_dim), dtype=mx.bfloat16)
    v = mx.zeros((1, 2, 8192, value_dim), dtype=mx.bfloat16)
    seen = []

    def spy(q, k, v, **kw):
        seen.append((q.shape[-1], k.shape[-1], v.shape[-1], kw.get("force_fused", False)))
        return mx.zeros((1, 8, 16, v.shape[-1]), dtype=mx.bfloat16)

    from unsloth_zoo.mlx.attention import fused_sdpa_over
    out = fused_sdpa_over(spy)(q, k, v, scale=1.0, mask="causal")
    assert out.shape[-1] == value_dim
    if widths is None:
        assert seen == [(head_dim, head_dim, value_dim, False)]
    else:
        assert seen == [(widths[0], widths[0], widths[1], True)]


def test_the_padded_copies_count_against_dequantizing_and_only_where_a_call_is_forced(monkeypatch):
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    assert forced_padding_row_bytes(192, 128, 2, 2, 8191) == 0
    # Scores outgrow the 4-bit copy plus V padded to 192, but not the copy plus K and V padded to 256.
    q_keys, q_values = _cache(1, 64, 8192, 192, 4, group_size=64, Dv=128)
    queries = _queries(1, 64, 768, 192)
    assert not dequantizing_is_smaller(queries, q_keys, q_values, 64)
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    assert dequantizing_is_smaller(queries, q_keys, q_values, 64)


@pytest.mark.parametrize("on_nax", [False, True])
def test_padded_192_128_prefill_holds_no_scores_and_matches_the_unpadded_attention(fused_attention, monkeypatch,
                                                                                   on_nax):
    monkeypatch.setattr(nax, "nax_available", lambda: on_nax)
    q = mx.random.normal((1, 8, 512, 192), key=mx.random.key(0)).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, 8192, 192), key=mx.random.key(1)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 8192, 128), key=mx.random.key(2)).astype(mx.bfloat16)
    mx.eval(q, k, v)
    scores = 8 * 512 * 8192 * 2
    call = lambda sdpa, *a: sdpa(*a, q, k, v, scale=192 ** -0.5, mask="causal")
    assert _peak_of(lambda: call(fused_attention)) >= scores
    # Only the padded copies of K and V remain, and the zoo reports what they cost.
    padding = forced_padding_row_bytes(192, 128, 2, 2, 8192) * 8192
    assert padding == 2 * 8192 * (512 if on_nax else 192) * 2
    assert _peak_of(lambda: call(mx.fast.scaled_dot_product_attention)) < padding + scores / 8
    got = call(mx.fast.scaled_dot_product_attention)
    want = fused_attention(*(x.astype(mx.float32) for x in (q, k, v)), scale=192 ** -0.5, mask="causal")
    assert got.shape == want.shape
    assert mx.abs(got.astype(mx.float32) - want).max().item() <= 0.02 * mx.abs(want).max().item()


@pytest.mark.parametrize("L, expected", [(1023, False), (1024, True)])
def test_mlxs_blocked_head_dim_512_route_counts_as_holding_no_full_scores(L, expected):
    if nax.nax_available():
        pytest.skip("the blocked route is off-NAX")
    q_keys, q_values = _cache(1, 1, 4096, 512, 8, group_size=32)
    queries = _queries(1, 16, L, 512)
    assert runtime_fuses(queries, q_keys, q_values, 32, "causal") is expected
    keys, values = (mx.dequantize(*c, group_size=32, bits=8).astype(queries.dtype) for c in (q_keys, q_values))
    mx.eval(keys, values, queries)
    scores = 16 * L * 4096 * 2
    stock = getattr(mx.fast.scaled_dot_product_attention, "__wrapped__", mx.fast.scaled_dot_product_attention)
    peak = _peak_of(lambda: stock(queries, keys, values, scale=512 ** -0.5, mask="causal"))
    assert (peak < scores / 2) is expected


@pytest.mark.parametrize("opt_out", ["0", "1"])
def test_unsloths_nax_opt_out_leaves_mlxs_own_nax_dispatch_in_place(monkeypatch, opt_out):
    monkeypatch.setattr(nax, "_nax_gpu", lambda: True)
    monkeypatch.setattr(nax, "_stock_nax_kernels", lambda: True)
    monkeypatch.setenv("UNSLOTH_MLX_NAX", opt_out)
    q_keys, q_values = _cache(1, 1, 4096, 512, 8, group_size=32)
    blocked_only = _queries(1, 16, 1024, 512)
    assert not runtime_fuses(blocked_only, q_keys, q_values, 32, "causal")
    assert fused_kernel_exists(_queries(1, 16, 2048, 512), q_keys, q_values, 32, "causal")


def test_a_quantized_head_dim_256_prefill_dequantizes_on_the_forced_route(fused_attention):
    q_keys, q_values = _cache(1, 2, 8192, 256, 8, group_size=64)
    queries = _queries(1, 8, 64, 256)
    assert runtime_fuses(queries, q_keys, q_values, 64, "causal")
    assert not runtime_fuses(queries[:, :, :15], q_keys, q_values, 64, "causal")
    assert not fused_kernel_exists(queries, q_keys, q_values, 64, "causal") or nax.nax_available()
    never = lambda *a, **kw: pytest.fail("the unfused runtime answered a forced call")
    # 512 rows: at 64 the copy still costs more than the scores.
    queries = _queries(1, 8, 512, 256)
    got = quantized_sdpa_over(never)(queries, q_keys, q_values, 256 ** -0.5, "causal", group_size=64, bits=8)
    want = dequantized_sdpa(queries, q_keys, q_values, 256 ** -0.5, "causal", group_size=64, bits=8)
    assert mx.array_equal(got, want).item()


def test_the_wrapper_takes_mlxs_own_keywords(fused_attention):
    q, k, v = _d256_call(1, 4)
    got = mx.fast.scaled_dot_product_attention(q=q, k=k, v=v, scale=1.0, mask="causal", stream=mx.gpu)
    assert mx.array_equal(got, fused_attention(q=q, k=k, v=v, scale=1.0, mask="causal")).item()


def test_installing_the_fused_route_twice_wraps_once(fused_attention):
    once = mx.fast.scaled_dot_product_attention
    install_fused_attention()
    assert mx.fast.scaled_dot_product_attention is once and once.__wrapped__ is fused_attention


def test_every_model_load_path_installs_the_patch():
    """Checked by AST since reaching each loader branch needs repositories this suite lacks."""
    import ast
    import inspect

    from unsloth_zoo.mlx import loader

    tree = ast.parse(inspect.getsource(loader))
    entry = next(n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained")

    def own_returns(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Return) and child.value is not None:
                yield child
            yield from own_returns(child)

    def funnelled(stmt):
        return (isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id == "_finish_load")

    returns = list(own_returns(entry))
    bypassing = [n.lineno for n in returns if not funnelled(n)]
    assert not bypassing, f"value returned without _finish_load at lines {bypassing}"
    assert len(returns) >= 4, f"loader return paths changed shape ({len(returns)} found)"

    helper = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_finish_load")
    shape = [type(n).__name__ for n in helper.body]
    assert set(shape[:-1]) == {"Expr"} and shape[-1] == "Return", \
        f"_finish_load is no longer straight-line: {shape}"
    assert isinstance(helper.body[0].value, ast.Constant), "expected a docstring first"
    calls = [stmt.value.func.id for stmt in helper.body[1:-1]
             if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)]
    assert {"install_quantized_attention", "install_fused_attention"} <= set(calls), \
        "_finish_load does not install the patches before returning"


def _sparse_training_case(kind, seed=13):
    from types import SimpleNamespace

    glm = pytest.importorskip("mlx_vlm.models.glm5_next.language")
    qwen = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    qsa = pytest.importorskip("mlx_vlm.models.qwen4_exp.qsa_kernel")
    mx.random.seed(seed)
    q = mx.random.normal((2, 4, 81, 64)).astype(mx.bfloat16)
    k, v = [mx.random.normal((2, 2, 96, 64)).astype(mx.bfloat16) for _ in range(2)]
    if kind == "indexed":
        module = pytest.importorskip("mlx_vlm.models.sparse_attention")
        idx = mx.random.randint(0, 96, (2, 81, 8))
        idx = mx.where(mx.arange(8) == 7, -1, idx)
        idx = mx.where(mx.arange(81)[None, :, None] == 4, -1, idx)
        call = lambda q, k, v: glm._sparse_prefill_attention(q, k, v, idx, 64 ** -.5)
        kernel_name = "_indexed_sparse_attention_kernel"
    else:
        module, kernel_name = qsa, "_qsa_sparse_attention_kernel"
        ends = mx.broadcast_to(mx.arange(10, 91), (2, 81))
        blocks = mx.broadcast_to(mx.array([0, 1]), (2, 81, 2))
        blocks = mx.where((mx.arange(2)[:, None, None] == 1) & (ends[..., None] >= 12),
                          blocks + 1, blocks)
        blocks = mx.where(mx.arange(81)[None, :, None] == 4, -1, blocks)
        ends = mx.where(mx.arange(81)[None, :] == 4, 0, ends)
        selection = SimpleNamespace(
            selected_blocks=blocks, query_ends=ends, complete_counts=ends // 4,
            left_padding=mx.zeros((2,), mx.int32), key_len=96)
        indexer = SimpleNamespace(compress_ratio=4, block_topk=2)
        factory = lambda: qwen.Qwen4ExpQSAIndexer.build_mask(indexer, selection)
        call = lambda q, k, v: qsa.dispatch_qsa_attention(
            q, k, v, blocks, ends, cache=None, scale=64 ** -.5,
            block_size=4, causal=True, mask="causal", mask_factory=factory)
    return (q, k, v), call, module, kernel_name


@pytest.mark.parametrize("kind", ["indexed", "qsa"])
@pytest.mark.parametrize("seed", [13, 41])
def test_sparse_training_matches_fused_forward_and_preserves_inference(kind, seed, monkeypatch):
    import contextvars
    from unsloth_zoo.mlx import utils

    inputs, call, module, kernel_name = _sparse_training_case(kind, seed)
    dispatches = []
    original = getattr(module, kernel_name)

    def observed(*args, **kwargs):
        kernel = original(*args, **kwargs)
        def invoke(*args, **kwargs):
            dispatches.append(True)
            return kernel(*args, **kwargs)
        return invoke

    monkeypatch.setattr(module, kernel_name, observed)
    expected = call(*inputs)
    mx.eval(expected)
    assert len(dispatches) == 1
    utils.acquire_mlx_training_patches()
    try:
        actual = call(*inputs)
        gradients = mx.grad(lambda q, k, v: call(q, k, v).astype(mx.float32).square().sum(),
                            argnums=(0, 1, 2))(*inputs)
        mx.eval(actual, gradients)
        assert len(dispatches) == 1
        assert _divergence(expected, actual) < 5e-3
        for row in range(2):
            assert _divergence(expected[row], actual[row]) < 5e-3
            for gradient in gradients:
                assert mx.all(mx.isfinite(gradient[row])).item()
                assert mx.max(mx.abs(gradient[row])).item() > 0
        assert mx.all(actual[:, :, 4] == 0).item()
        # A concurrent inference context and nested evaluation both keep the kernel.
        other = contextvars.Context().run(call, *inputs)
        mx.eval(other)
        paused = utils.pause_mlx_training_patches()
        try:
            evaluated = call(*inputs)
            mx.eval(evaluated)
        finally:
            utils.resume_mlx_training_patches(paused)
        assert len(dispatches) == 3
        assert mx.array_equal(expected, other).item()
        assert mx.array_equal(expected, evaluated).item()
    finally:
        utils.release_mlx_training_patches()
    after = call(*inputs)
    mx.eval(after)
    assert len(dispatches) == 4
    assert mx.array_equal(expected, after).item()


@pytest.mark.parametrize("key_kind", ["array", "tuple", "list", "take"])
def test_training_index_consumers_detach_only_integer_keys(key_kind):
    import contextvars
    from unsloth_zoo.mlx import utils

    original = mx.array.__getitem__
    x = mx.array([[1.1, 0.2, 2.3], [2.1, 1.2, 0.3]])
    def loss(x):
        idx = x[:, :2].astype(mx.int32)
        values = x.T
        if key_kind == "take":
            return mx.take(values, indices=idx, axis=0).sum()
        key = idx if key_kind == "array" else (idx,)
        if key_kind == "list":
            key = [idx]
        return values[key].sum()

    with pytest.raises(ValueError, match="VJP with respect to indices"):
        mx.eval(mx.grad(loss)(x))
    utils.acquire_mlx_training_patches()
    try:
        with pytest.raises(ValueError, match="VJP with respect to indices"):
            contextvars.Context().run(lambda: mx.eval(mx.grad(loss)(x)))
        gradient = mx.grad(loss)(x)
        mx.eval(gradient)
        assert mx.array_equal(gradient, mx.array([[1., 2., 1.], [1., 2., 1.]])).item()
    finally:
        utils.release_mlx_training_patches()
    assert mx.array.__getitem__ is original


def test_sparse_training_installs_for_imported_aliases_and_missing_modules(monkeypatch):
    import types
    from unsloth_zoo.mlx import attention, utils

    sparse = pytest.importorskip("mlx_vlm.models.sparse_attention")
    original = getattr(sparse.indexed_sparse_attention,
                       "_unsloth_sparse_attention_original", sparse.indexed_sparse_attention)
    consumer = types.ModuleType("mlx_vlm.models.future_consumer")
    consumer.other_name = original
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)
    utils.acquire_mlx_training_patches()
    try:
        assert consumer.other_name is sparse.indexed_sparse_attention
        assert consumer.other_name(None) is None
    finally:
        utils.release_mlx_training_patches()
    for path in ("mlx_vlm.models.sparse_attention", "mlx_vlm.models.qwen4_exp.qsa_kernel"):
        monkeypatch.delitem(sys.modules, path, raising=False)
    attention.install_sparse_attention_training()


def test_qsa_wrapper_forwards_unknown_kwargs_outside_training():
    from unsloth_zoo.mlx import attention

    def dispatch(queries, keys, values, block_indices, query_ends, *, cache, scale,
                 block_size, causal, mask, mask_factory, allow_sparse_decode=False,
                 future_flag=None):
        return future_flag

    wrapped = attention._qsa_attention_training_over(dispatch)
    assert wrapped(*[None] * 5, cache=None, scale=1., block_size=4, causal=True,
                   mask=None, mask_factory=None, future_flag="kept") == "kept"


def _stock_selection(scores, complete, topk):
    # mlx-vlm 0.7.4 Qwen4ExpQSAIndexer.select_from_projected after the per-head scores, sorted.
    blocks = mx.sum(mx.maximum(scores, 0), axis = 1) / math.sqrt(128)
    blocks = mx.where(mx.arange(scores.shape[-1])[None, None] < complete[..., None], blocks, -mx.inf)
    picks = mx.argpartition(blocks, kth = -topk, axis = -1)[..., -topk:].astype(mx.int32)
    return mx.sort(mx.where(picks < complete[..., None], picks, -1), axis = -1)


@pytest.mark.parametrize("threads", [1024, 512])
@pytest.mark.parametrize("kind", ["normal", "ties", "zeros", "nan", "negzero"])
def test_qsa_block_selection_picks_argpartitions_set(kind, threads, monkeypatch):
    from unsloth_zoo.mlx import attention
    if threads > attention._select_threads():
        pytest.skip("this GPU launches fewer selection threads")
    monkeypatch.setattr(attention, "_select_threads", lambda: threads)
    mx.random.seed(len(kind))
    for B, L, nb in [(1, 1, 1025), (1, 2, 70000), (2, 3, 4096), (1, 300, 1500), (1, 64, 40000)]:
        scores = mx.random.normal((B, 4, L, nb))
        draw = mx.random.uniform(shape = scores.shape)
        scores = {"ties": mx.round(scores * 2) / 2, "zeros": mx.where(draw < 0.9, -1.0, scores),
                  "nan": mx.where(draw < 0.001, mx.nan, scores), "negzero": mx.where(draw < 0.5, -0.0, scores),
                  }.get(kind, scores)
        # Rows straddle the top-k: some see fewer complete blocks than it, the rest more.
        complete = mx.broadcast_to(nb - L + mx.arange(L, dtype = mx.int32), (B, L)) - (B * L > 3) * (nb - 600)
        assert mx.array_equal(select_blocks(scores, complete, 512, 128), _stock_selection(scores, complete, 512)).item()


@pytest.mark.parametrize("architecture, threads", [("applegpu_g13s", 512), ("applegpu_g14d", 512),
                                                   ("applegpu_g15s", 1024), ("applegpu_g17p", 1024), ("", 512)])
def test_qsa_block_selection_fits_the_gpu_family(architecture, threads, monkeypatch):
    from unsloth_zoo.mlx import attention
    monkeypatch.setattr(mx, "device_info", lambda *_: {"architecture": architecture})
    attention._select_threads.cache_clear()
    try:
        assert attention._select_threads() == threads
    finally:
        attention._select_threads.cache_clear()


@pytest.mark.parametrize("kind", ["normal", "ties"])
def test_qsa_block_selection_of_a_trees_rows_reads_their_own_path_blocks(kind):
    mx.random.seed(len(kind))
    L, nb, extra = 8, 1500, 3
    scores, own = mx.random.normal((1, 4, L, nb)), mx.random.normal((L, 4, 1, extra))
    if kind == "ties":
        scores, own = mx.round(scores * 2) / 2, mx.round(own * 2) / 2
    own = own + 100 * (mx.arange(L) % 2 == 0)[:, None, None, None] * (mx.arange(4) == 2)[None, :, None, None] * (
        mx.arange(extra) == 0)
    whole = mx.concatenate([scores, own.transpose(2, 1, 0, 3)], axis = -1)
    complete = nb - 1 + mx.arange(L, dtype = mx.int32)[None] % 5
    assert mx.array_equal(select_blocks(scores, complete, 512, 128, own), _stock_selection(whole, complete, 512)).item()
    with pytest.raises(ValueError, match = "do not fit"):
        select_blocks(scores, complete, 512, 128, own[:-1])


def test_qsa_block_selection_reuses_dimensions_across_layers(monkeypatch):
    dims = []
    kernel = attention._select_kernel

    def launch(own = False):
        def capture(**kw):
            dims.append(kw["inputs"][3])
            return kernel(own)(**kw)
        return capture

    monkeypatch.setattr(attention, "_select_kernel", launch)
    scores, complete = mx.zeros((1, 4, 2, 64)), mx.full((1, 2), 64, mx.int32)
    for own in (None, mx.zeros((2, 4, 1, 3)), None):
        mx.eval(select_blocks(scores, complete, 4, 128, own))
    assert dims[0] is dims[2] and dims[0].tolist() == [64, 2, 0] and dims[1].tolist() == [64, 2, 3]


def test_qsa_block_selection_refuses_a_zero_budget():
    scores, complete = mx.random.normal((1, 4, 2, 64)), mx.full((1, 2), 64, dtype = mx.int32)
    with pytest.raises(ValueError, match = "topk >= 1"):
        select_blocks(scores, complete, 0, 128)


def test_qsa_long_index_rows_keep_stable_ties_and_full_buckets(monkeypatch):
    from unsloth_zoo.mlx import attention
    if attention._select_threads() != 1024:
        pytest.skip("needs 1024 threads per group")
    kernel, widths = attention._select_keys_kernel, []
    monkeypatch.setattr(attention, "_select_keys_kernel", lambda wide: widths.append(wide) or kernel(wide))
    complete = mx.array([[7, 2049, 5173, 6143], [6143, 5173, 2049, 7]], mx.int32)
    for threads, n in ((1024, 6143), (1024, 6144), (1024, 32773), (512, 6144)):
        monkeypatch.setattr(attention, "_select_threads", lambda: threads)
        ids = mx.arange(n, dtype = mx.uint32)
        random = mx.random.randint(0, 1 << 30, (n,), dtype = mx.uint32, key = mx.random.key(n))
        rows = mx.stack([ids, ids % 71, random, mx.where(ids % 13 == 0, mx.array(0xffffffff, mx.uint32), random)])
        keys = mx.stack([rows, rows[::-1]])
        counts = mx.where(complete == 6143, n, complete)
        monkeypatch.setattr(attention, "_index_order_keys", lambda *args: keys)
        got = score_and_select_blocks(mx.zeros((2, 1, 4, 128)), mx.zeros((2, 1, n, 128)), counts, 512, 128)
        for b in range(2):
            for row in range(4):
                valid = keys[b, row, :counts[b, row].item()].tolist()
                picks = sorted(range(len(valid)), key = valid.__getitem__)[-512:]
                assert got[b, row].tolist() == [-1] * (512 - len(picks)) + sorted(picks)
    assert widths == [False, True, True, False]


def test_qsa_score_and_select_blocks_nax(monkeypatch):
    from unsloth_zoo.mlx import attention as qsa_attn
    q, k = mx.zeros((1, 4, 64, 128), mx.bfloat16), mx.zeros((1, 1, 600, 128), mx.bfloat16)
    assert score_and_select_supported(q, k, 512) == nax.nax_available()
    assert not score_and_select_supported(q[:, :, :63], k, 512) and not score_and_select_supported(q, k[:, :, :512], 512)
    assert not score_and_select_supported(mx.zeros((1, 4, 64, 256), mx.bfloat16), mx.zeros((1, 1, 128, 256), mx.bfloat16), 64)
    assert not qsa_attn.score_and_select_shape_supported(32, 64, 64, 8, mx.bfloat16) and qsa_attn.INDEX_SCORES_PROBE_KEY == nax._source_probe_key("qsa_index_scores", qsa_attn.__file__)
    with pytest.raises(ValueError, match = "heads"):
        select_blocks(mx.zeros((1, 32, 2, 16)), mx.full((1, 2), 16, mx.int32), 4, 64)
    # 12-head 1-ULP tie: MLX col_reduce_small pairs heads 1 and 9 in lane 1 (2^24 + 2 > 2^24), unlike sequential order.
    q12, k12 = mx.zeros((1, 12, 64, 64), mx.bfloat16), mx.zeros((1, 1, 4, 64), mx.bfloat16)
    q12 = q12.at[:, 0, :, 0].add(4096.0).at[:, 1, :, 1].add(1.0).at[:, 9, :, 1].add(1.0)
    k12 = k12.at[:, :, :2, 0].add(4096.0).at[:, :, 0, 1].add(1.0)
    s12, c12 = q12.astype(mx.float32) @ k12.astype(mx.float32).transpose(0, 1, 3, 2), mx.full((1, 64), 4, mx.int32)
    stock12 = mx.argpartition(mx.sum(mx.maximum(s12, 0.0), axis = 1) / 8.0, -1, axis = -1)[..., -1:]
    assert mx.all(stock12 == 0).item() and mx.array_equal(select_blocks(s12, c12, 1, 64), stock12).item()
    if not nax.nax_available():
        pytest.skip("needs the neural accelerators")
    probe_index_scores()
    assert mx.array_equal(score_and_select_blocks(q12, k12, c12, 1, 64), stock12).item()
    with pytest.raises(ValueError, match = "heads"):
        score_and_select_blocks(mx.zeros((1, 32, 64, 64), mx.bfloat16), mx.zeros((1, 1, 16, 64), mx.bfloat16), c12, 4, 64)
    q2 = mx.random.normal((2, 4, 130, 128), key = mx.random.key(41)).astype(mx.float16)
    k2 = mx.random.normal((2, 1, 600, 128), key = mx.random.key(42)).astype(mx.float16)
    comp = mx.stack([mx.linspace(520, 599, 130).astype(mx.int32), mx.linspace(599, 525, 130).astype(mx.int32)])
    ref = select_blocks(q2.astype(mx.float32) @ k2.astype(mx.float32).transpose(0, 1, 3, 2), comp, 512, 128)
    with monkeypatch.context() as mp:
        mp.setattr(qsa_attn, "_INDEX_KEYS_MAX_ELEMS", 64 * 600)
        got = score_and_select_blocks(q2, k2, comp, 512, 128)
    assert mx.min(mx.mean((mx.sort(got, axis = -1) == mx.sort(ref, axis = -1)).astype(mx.float32), axis = -1)).item() >= 0.98
    for B, H, D, L, P, topk, dtype in ((1, 1, 64, 65, 130, 32, mx.bfloat16), (2, 12, 192, 67, 150, 48, mx.float16), (1, 4, 240, 64, 140, 64, mx.bfloat16)):
        qg, kg = mx.random.normal((B, H, L, D), key = mx.random.key(H + D)).astype(dtype), mx.random.normal((B, 1, P, D), key = mx.random.key(P + D)).astype(dtype)
        assert score_and_select_supported(qg, kg, topk)
        cg = mx.broadcast_to(mx.arange(P - L + 1, P + 1, dtype = mx.int32)[None], (B, L))
        gg, rg = score_and_select_blocks(qg, kg, cg, topk, D), select_blocks(qg.astype(mx.float32) @ kg.astype(mx.float32).transpose(0, 1, 3, 2), cg, topk, D)
        assert mx.min(mx.mean((mx.sort(gg, axis = -1) == mx.sort(rg, axis = -1)).astype(mx.float32), axis = -1)).item() >= 0.95


def _qsa_attn(h = 4, d = 128, budget = 256, dtype = mx.bfloat16):
    from mlx_vlm.models.qwen4_exp import language as qwen4
    cfg = qwen4.TextConfig(
        model_type = "qwen4_exp", hidden_size = 256, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 64, vocab_size = 64, linear_num_value_heads = 4,
        linear_num_key_heads = 2, linear_key_head_dim = 64, linear_value_head_dim = 64, linear_conv_kernel_dim = 4,
        num_experts = 2, num_experts_per_tok = 1, shared_expert_intermediate_size = 128, moe_intermediate_size = 128,
        rms_norm_eps = 1e-6, max_position_embeddings = 4096, indexer_n_heads = h, indexer_kv_heads = 1,
        indexer_head_dim = d, indexer_budget = budget, indexer_compress_ratio = 4,
    )
    attn = qwen4.Qwen4ExpAttention(cfg)
    attn.set_dtype(dtype); attn.eval()
    return qwen4, attn


def test_qsa_trivial_prefix_skips_scoring_and_uses_causal_sdpa(monkeypatch):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import attention as qsa_attn, inference as decode
    qwen4, attn = _qsa_attn(budget = 512)
    x = mx.random.normal((1, 80, 256), key = mx.random.key(51)).astype(mx.bfloat16)
    ref_out, ref_sel = attn(x, mask = "causal", cache = qwen4.QSAKVCache()), attn.indexer.select(x, qwen4.QSAKVCache(), None)
    sdpa_calls, orig_sdpa = [], mx.fast.scaled_dot_product_attention
    monkeypatch.setattr(qsa_attn, "select_blocks", lambda *a, **kw: pytest.fail("select_blocks should not run"))
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", lambda *a, **kw: sdpa_calls.append(kw.get("mask")) or orig_sdpa(*a, **kw))
    monkeypatch.setattr(decode, "_QSA_VERDICTS", {})
    with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
        got_off = attn(x, mask = "causal", cache = qwen4.QSAKVCache())
        assert sdpa_calls == []
        tok = decode._INT8_PREFILL_CHECKS.set([])
        try: got_out = attn(x, mask = "causal", cache = qwen4.QSAKVCache())
        finally: decode._INT8_PREFILL_CHECKS.reset(tok)
        got_sel = attn.indexer.select(x, qwen4.QSAKVCache(), None)
    assert sdpa_calls == ["causal"] and mx.array_equal(got_sel.selected_blocks, mx.sort(ref_sel.selected_blocks, axis = -1)).item()
    assert max(mx.abs(g.astype(mx.float32) - ref_out.astype(mx.float32)).max().item() for g in (got_off, got_out)) <= 2e-2
    x_idx, x_tail = (mx.random.normal((1, n, 256), key = mx.random.key(k)).astype(mx.bfloat16) for n, k in ((496, 52), (16, 53)))
    def _ahead():
        c = qwen4.QSAKVCache(); attn.indexer.select(x_idx, c, None); c.offset = 512
        return c
    ref_ahead = attn.indexer.select(x_tail, _ahead(), None)
    assert mx.sort(ref_ahead.selected_blocks[0, -1]).tolist()[:4] == [0, 1, 2, 3]
    for preset in ({}, {(4, 128, 128, False): True}):
        monkeypatch.setattr(decode, "_QSA_VERDICTS", dict(preset))
        with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
            assert mx.array_equal(mx.sort(attn.indexer.select(x_tail, _ahead(), None).selected_blocks, axis = -1), mx.sort(ref_ahead.selected_blocks, axis = -1)).item()
    x_bp, x_bv = (mx.random.normal((2, n, 256), key = mx.random.key(k)).astype(mx.bfloat16) for n, k in ((32, 56), (4, 57)))
    for lp in ([0, 0], [0, 4]):
        bc_ref, bc_got = qwen4.BatchQSAKVCache(lp), qwen4.BatchQSAKVCache(lp)
        refs = (attn(x_bp, mask = "causal", cache = bc_ref), attn(x_bv, mask = "causal", cache = bc_ref), attn.indexer.select(x_bv, bc_ref, None))
        monkeypatch.setattr(decode, "_QSA_VERDICTS", {})
        with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
            gots = (attn(x_bp, mask = "causal", cache = bc_got), attn(x_bv, mask = "causal", cache = bc_got), attn.indexer.select(x_bv, bc_got, None))
        assert mx.array_equal(mx.sort(gots[2].selected_blocks, axis = -1), mx.sort(refs[2].selected_blocks, axis = -1)).item()
        assert max(mx.abs(g.astype(mx.float32) - r.astype(mx.float32)).max().item() for g, r in zip(gots[:2], refs[:2])) <= 2e-2
    _, attn32 = _qsa_attn(h = 32, d = 64, budget = 64)
    x32 = mx.random.normal((1, 80, 256), key = mx.random.key(58)).astype(mx.bfloat16)
    monkeypatch.setattr(decode, "_QSA_VERDICTS", {}); monkeypatch.setattr(decode, "_QSA_TREE_VERDICTS", {})
    with decode.fused_qsa_attention(attn32):
        assert attn32.indexer.select(x32, qwen4.QSAKVCache(), None).selected_blocks.shape == (1, 80, 16) and not decode._QSA_VERDICTS
        assert decode._qsa_tree_pick_routes(32) == (False,) and decode._qsa_tree_pick_routes(4) == (False, True) and not decode._qsa_tree_kernel_picks(attn32.indexer)
        lm32, c32 = SimpleNamespace(model = SimpleNamespace(layers = [SimpleNamespace(self_attn = attn32)])), qwen4.QSAKVCache()
        c32.keys, c32.offset = mx.zeros((1, 2, 128, 64), mx.bfloat16), 128
        with monkeypatch.context() as mp:
            mp.delitem(sys.modules, "mlx_vlm.models.qwen4_exp.language")
            decode._qsa_tree_admit(lm32, [c32], 4)
            assert list(decode._QSA_TREE_VERDICTS) == [(decode._qsa_tree_geometry(attn32, mx.bfloat16), 4, False)] and decode.tree_verify_fits(lm32, [c32], 4)


def test_qsa_nax_sparse_prefill_settles_multirow_verdict(monkeypatch):
    if not nax.nax_available():
        pytest.skip("needs the neural accelerators")
    from unsloth_zoo.mlx import attention as qsa_attn, inference as decode
    qwen4, attn = _qsa_attn()
    x_pre, x_suf = (mx.random.normal((2, n, 256), key = mx.random.key(k)).astype(mx.bfloat16) for n, k in ((240, 54), (80, 55)))
    def _resumed(mod, xp, xs):
        c = qwen4.QSAKVCache(); mod(xp, mask = "causal", cache = c)
        return mod.indexer.select(xs, c, None)
    ref_sel = _resumed(attn, x_pre, x_suf)
    eq = lambda a, b: mx.array_equal(mx.sort(a, axis = -1), mx.sort(b, axis = -1)).item()
    nax_calls, sel_calls, bad_calls = [], [], []
    orig_fused, orig_sel = qsa_attn.score_and_select_blocks, qsa_attn.select_blocks
    bad_fused = lambda q, p, c, k, d: (bad_calls.append(1), mx.where(mx.arange(q.shape[2])[None, :, None] == 20, -1, orig_fused(q, p, c, k, d)))[1]
    def _reset(v = None, fv = None):
        monkeypatch.setattr(decode, "_QSA_VERDICTS", {} if v is None else dict(v))
        monkeypatch.setattr(decode, "_QSA_FUSED_VERDICTS", {} if fv is None else dict(fv))
        nax_calls.clear(); sel_calls.clear(); bad_calls.clear()

    monkeypatch.setattr(qsa_attn, "score_and_select_blocks", lambda *a, **kw: nax_calls.append(1) or orig_fused(*a, **kw))
    monkeypatch.setattr(qsa_attn, "select_blocks", lambda *a, **kw: sel_calls.append(1) or orig_sel(*a, **kw))
    _reset()
    with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
        g1, g2 = _resumed(attn, x_pre, x_suf), _resumed(attn, x_pre, x_suf)
    assert decode._QSA_VERDICTS[(4, 128, 64, False)] is True and decode._QSA_FUSED_VERDICTS[(4, 128, 64, mx.bfloat16)] is True
    assert nax_calls == [1, 1] and sel_calls == [1] and eq(g1.selected_blocks, ref_sel.selected_blocks) and eq(g2.selected_blocks, ref_sel.selected_blocks)
    monkeypatch.setattr(qsa_attn, "score_and_select_blocks", bad_fused); _reset()
    with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
        fb1, fb2 = _resumed(attn, x_pre, x_suf), _resumed(attn, x_pre, x_suf)
    assert bad_calls == [1] and sel_calls == [1, 1] and decode._QSA_VERDICTS[(4, 128, 64, False)] is True and decode._QSA_FUSED_VERDICTS[(4, 128, 64, mx.bfloat16)] is False
    assert eq(fb1.selected_blocks, ref_sel.selected_blocks) and eq(fb2.selected_blocks, ref_sel.selected_blocks)
    monkeypatch.setattr(qsa_attn, "select_blocks", lambda s, c, k, d: mx.where(mx.arange(s.shape[2])[None, :, None] == 20, -1, orig_sel(s, c, k, d))); _reset()
    with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
        assert eq(_resumed(attn, x_pre, x_suf).selected_blocks, ref_sel.selected_blocks) and decode._QSA_VERDICTS[(4, 128, 64, False)] is False

    _, attn_f32 = _qsa_attn(dtype = mx.float32)
    c_mix, c_mix_ref = qwen4.QSAKVCache(), qwen4.QSAKVCache()
    attn_f32(x_pre.astype(mx.float32), mask = "causal", cache = c_mix); attn_f32(x_pre.astype(mx.float32), mask = "causal", cache = c_mix_ref)
    ref_mix = attn.indexer.select(x_suf, c_mix_ref, None)
    monkeypatch.setattr(qsa_attn, "select_blocks", lambda *a, **kw: sel_calls.append(1) or orig_sel(*a, **kw))
    monkeypatch.setattr(qsa_attn, "score_and_select_blocks", orig_fused); _reset({(4, 128, 64, False): True})
    with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
        assert eq(attn.indexer.select(x_suf, c_mix, None).selected_blocks, ref_mix.selected_blocks) and sel_calls == [1] and decode._QSA_FUSED_VERDICTS == {}
    c_pre = qwen4.QSAKVCache(); attn(x_pre, mask = "causal", cache = c_pre); qk_suf = attn.indexer.index_qk_proj(x_suf)
    mx.eval(c_pre.index_keys, c_pre.index_position_ids, c_pre.index_block_keys, qk_suf); sel_calls.clear()
    def _compiled(qk_in):
        c = qwen4.QSAKVCache()
        c.offset, c.index_keys, c.index_position_ids, c.index_block_keys, c.index_block_ratio = c_pre.offset, c_pre.index_keys, c_pre.index_position_ids, c_pre.index_block_keys, c_pre.index_block_ratio
        return attn.indexer.select_from_projected(qk_in, c, None).selected_blocks
    with decode.fused_qsa_attention(attn), decode.fast_qsa_prefill(attn):
        assert eq(mx.compile(_compiled)(qk_suf), ref_sel.selected_blocks) and decode._QSA_FUSED_VERDICTS == {} and sel_calls == [1]

    monkeypatch.setattr(qsa_attn, "select_blocks", orig_sel); monkeypatch.setattr(qsa_attn, "score_and_select_blocks", bad_fused)
    for vh, vbud, vdt in ((4, 256, mx.float16), (2, 256, mx.bfloat16), (4, 128, mx.bfloat16)):
        _, va = _qsa_attn(h = vh, budget = vbud, dtype = vdt); vref = _resumed(va, x_pre.astype(vdt), x_suf.astype(vdt))
        _reset({(4, 128, 64, False): True}, {(4, 128, 64, mx.bfloat16): True})
        with decode.fused_qsa_attention(va), decode.fast_qsa_prefill(va):
            vgot = _resumed(va, x_pre.astype(vdt), x_suf.astype(vdt))
        assert bad_calls == [1] and decode._QSA_FUSED_VERDICTS[(vh, 128, vbud // 4, vdt)] is False and eq(vgot.selected_blocks, vref.selected_blocks)
    _, ga = _qsa_attn(h = 12, d = 96, budget = 256); _reset()
    monkeypatch.setattr(qsa_attn, "score_and_select_blocks", lambda *a, **kw: nax_calls.append(1) or orig_fused(*a, **kw))
    with decode.fused_qsa_attention(ga), decode.fast_qsa_prefill(ga):
        _resumed(ga, x_pre, x_suf[:, :32])
        assert decode._QSA_VERDICTS[(12, 96, 64, False)] is True and (12, 96, 64, mx.bfloat16) not in decode._QSA_FUSED_VERDICTS
        _resumed(ga, x_pre, x_suf)
    assert nax_calls == [1] and decode._QSA_FUSED_VERDICTS[(12, 96, 64, mx.bfloat16)] is True


def test_qsa_fast_prefill_matches_fp32_attention():
    if not nax.nax_available():
        pytest.skip("needs the neural accelerators")
    probe_fast_prefill()
    probe_grouped_prefill()


@pytest.mark.skipif(not nax.nax_available(), reason = "needs the neural accelerators")
def test_qsa_grouped_prefill_masks_each_row_of_a_group_on_one_pipeline(monkeypatch):
    B, H, KV, topk, kernels, templates = 2, 32, 4, 64, attention._grouped_prefill_kernels(), ([], [])
    monkeypatch.setattr(attention, "_grouped_prefill_kernels", lambda: [
        lambda f = f, log = log, **kw: log.append(kw["template"]) or f(**kw) for f, log in zip(kernels, templates)])
    for L, N, first in ((66, 1501, 0), (71, 8500, 2016)):   # block 2048 starts the lists' second pass
        q, k, v = (mx.random.normal((B, h, n, 256), key = mx.random.key(n + i)).astype(mx.bfloat16)
                   for i, (h, n) in enumerate(((H, L), (KV, N), (KV, N))))
        ends = mx.stack([mx.arange(N - L + 40, N + 40), mx.arange(L) // 9 * 4 + mx.arange(L) % 3]).astype(mx.int32)
        picks = mx.random.randint(first, first + 96, (B, L, topk), key = mx.random.key(5)).astype(mx.int32)
        picks = mx.where(picks < mx.minimum(ends, N)[..., None] // 4, picks, -1)
        assert grouped_prefill_supported(q, k, picks, 4, v)
        _assert_rounding_close(grouped_prefill_attention(q, k, v, picks, ends, 256 ** -0.5),
                               _fp32_prefill(q, k, v, picks, mx.minimum(ends, N), 256 ** -0.5), "grouped", attention.GROUPED_PREFILL_MATCHING)
    assert all(log[0] == log[1] for log in templates)
    long = mx.zeros((B, KV, attention.GROUPED_PREFILL_MAX_KEYS + 1, 256), mx.bfloat16)
    assert not grouped_prefill_supported(q, long, picks, 4, long)
    assert not grouped_prefill_supported(q[:, :16], k, picks, 4, v) and not grouped_prefill_supported(q, k, picks, 8, v)


@pytest.mark.parametrize("change", [None, "qwen4", "batch", "heads", "kv_heads", "width", "dtype", "topk", "block",
                                    "uneven", "wide_group", "bad_width", "bad_block", "fp32", "rows"])
def test_qsa_fast_prefill_covers_only_the_measured_layout(change):
    B, H, KV, D, L, topk, block, dtype = 1, 24, 2, 256, 64, 512, 4, mx.bfloat16
    B, H, KV, D, L, topk, block, dtype = {"qwen4": (B, 16, KV, D, L, topk, block, dtype),
        "batch": (2, H, KV, D, L, topk, block, dtype), "heads": (B, 12, KV, D, L, topk, block, dtype),
        "kv_heads": (B, H, 4, D, L, topk, block, dtype), "width": (B, H, KV, 128, L, topk, block, dtype),
        "dtype": (B, H, KV, D, L, topk, block, mx.float16), "topk": (B, H, KV, D, L, 256, block, dtype),
        "block": (B, H, KV, D, L, topk, 8, dtype), "uneven": (B, 24, 5, D, L, topk, block, dtype),
        "wide_group": (B, 34, 2, D, L, topk, block, dtype), "bad_width": (B, H, KV, 96, L, topk, block, dtype),
        "bad_block": (B, H, KV, D, L, topk, 64, dtype), "fp32": (B, H, KV, D, L, topk, block, mx.float32),
        "rows": (B, H, KV, D, 63, topk, block, dtype),
    }.get(change, (B, H, KV, D, L, topk, block, dtype))
    queries, keys = mx.zeros((B, H, L, D), dtype), mx.zeros((B, KV, 4096, D), dtype)
    covered = change not in ("dtype", "uneven", "wide_group", "bad_width", "bad_block", "fp32", "rows")
    assert fast_prefill_supported(queries, keys, mx.zeros((B, L, topk), mx.int32), block) == covered


def test_qsa_prefill_reference_matches_mlx_vlm():
    from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention
    for q, k, v, picks, ends in _probe_cases():
        _assert_rounding_close(_fp32_prefill(q, k, v, picks, ends, 256 ** -0.5),
                               qsa_sparse_attention(q, k, v, picks, ends, scale = 256 ** -0.5, block_size = 4),
                               q.shape[2:3] + k.shape[2:3])


def test_qsa_simd_prefill_matches_fp32_attention():
    probe_simd_prefill()


def test_qsa_prefill_paired_odd_and_empty_rows():
    L, N = 65, 4101
    q = mx.random.normal((1, 16, L, 256), key = mx.random.key(11)).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, N, 256), key = mx.random.key(12)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, N, 256), key = mx.random.key(13)).astype(mx.bfloat16)
    ends = mx.arange(N - L + 1, N + 1, dtype = mx.int32)[None]
    complete = ends // 4
    scores = mx.random.uniform(shape = (1, L, N // 4), key = mx.random.key(14))
    picks = mx.argpartition(scores, kth = -512, axis = -1)[..., -512:].astype(mx.int32)
    picks = mx.where(picks < complete[..., None], picks, -1)
    row = mx.arange(L)[None, :, None]
    picks = mx.where((row == 0) | (row == 3), -1, picks)
    ends = mx.where((mx.arange(L)[None, :] == 0) | (mx.arange(L)[None, :] == 3), 0, ends)
    ref = _fp32_prefill(q, k, v, picks, ends, 256 ** -0.5)
    got_simd = simd_prefill_attention(q, k, v, picks, ends, 256 ** -0.5)
    _assert_rounding_close(got_simd, ref, (16, L, "simd"))
    if nax.nax_available():
        got_fast = fast_prefill_attention(q, k, v, picks, ends, 256 ** -0.5)
        _assert_rounding_close(got_fast, ref, (16, L, "fast"))
        _assert_rounding_close(grouped_prefill_attention(q, k, v, picks, ends, 256 ** -0.5), ref, (16, L, "grouped"),
                               attention.GROUPED_PREFILL_MATCHING)


@pytest.mark.parametrize("B, H, KV, D, bs, topk, dtype", [
    (2, 4, 4, 64, 1, 32, mx.bfloat16),
    (2, 16, 4, 128, 2, 48, mx.float16),
    (1, 24, 2, 192, 4, 64, mx.bfloat16),
    (1, 16, 4, 128, 8, 32, mx.bfloat16),
    (1, 8, 2, 128, 8, 32, mx.float16),
    (1, 32, 2, 128, 16, 24, mx.bfloat16),
    (2, 8, 2, 64, 32, 16, mx.bfloat16),
    (1, 8, 2, 128, 64, 8, mx.float16),
])
def test_qsa_prefill_generalized_shapes_match_fp32(B, H, KV, D, bs, topk, dtype):
    L = 65
    N = max(L + 16, bs * (topk + 20) + (bs // 2 or 1))
    q = mx.random.normal((B, H, L, D), key = mx.random.key(B + H + D)).astype(dtype)
    k = mx.random.normal((B, KV, N, D), key = mx.random.key(B + KV + bs)).astype(dtype)
    v = mx.random.normal((B, KV, N, D), key = mx.random.key(B + topk + D)).astype(dtype)
    ends = mx.broadcast_to(mx.arange(N - L + 1, N + 1, dtype = mx.int32)[None], (B, L))
    complete = ends // bs
    scores = mx.random.uniform(shape = (B, L, N // bs), key = mx.random.key(7))
    picks = mx.argpartition(scores, kth = -topk, axis = -1)[..., -topk:].astype(mx.int32)
    picks = mx.where(picks < complete[..., None], picks, -1)
    ref = _fp32_prefill(q, k, v, picks, ends, D ** -0.5, block_size = bs)
    assert simd_prefill_supported(q, k, picks, bs, v)
    _assert_rounding_close(simd_prefill_attention(q, k, v, picks, ends, D ** -0.5, block_size = bs), ref, (B, H, D, bs, "simd"))
    nax_ok = dtype == mx.bfloat16 and bs in (4, 8, 16, 32)
    assert fast_prefill_supported(q, k, picks, bs, v) == nax_ok
    if nax_ok and nax.nax_available():
        from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention
        got_fast = fast_prefill_attention(q, k, v, picks, ends, D ** -0.5, block_size = bs)
        got_stock = qsa_sparse_attention(q, k, v, picks, ends, scale = D ** -0.5, block_size = bs)
        _assert_rounding_close(got_fast, ref, (B, H, D, bs, "fast"))
        err_fast, err_stock = mx.abs(got_fast.astype(mx.float32) - ref), mx.abs(got_stock.astype(mx.float32) - ref)
        assert mx.sqrt(mx.mean(err_fast * err_fast)).item() <= 1.05 * mx.sqrt(mx.mean(err_stock * err_stock)).item() + 1e-6
        assert err_fast.max().item() <= 2.0 * err_stock.max().item() + 1e-5


@pytest.mark.parametrize("heads, topk", [(4, 512), (32, 512), (24, 256)])
def test_qsa_simd_prefill_matches_other_query_groups(heads, topk):
    from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention
    L, N = 64, 2400
    q = mx.random.normal((1, heads, L, 256), key = mx.random.key(1)).astype(mx.bfloat16)
    k, v = (mx.random.normal((1, 2, N, 256), key = mx.random.key(i)).astype(mx.bfloat16) for i in (2, 3))
    ends = mx.arange(N - L + 1, N + 1, dtype = mx.int32)[None]
    picks = mx.argsort(mx.random.uniform(shape = (1, L, 584), key = mx.random.key(4)), axis = -1)[..., :topk]  # complete blocks
    native = qsa_sparse_attention(q, k, v, picks, ends, scale = 0.0625, block_size = 4).astype(mx.float32)
    got = simd_prefill_attention(q, k, v, picks, ends, 0.0625).astype(mx.float32)
    assert mx.abs(got - native).max().item() <= 0.02 * mx.abs(native).max().item()


@pytest.mark.parametrize("change", [None, "group", "topk", "batch", "width", "dtype", "block",
                                    "uneven", "wide_group", "bad_width", "bad_block", "fp32", "rows"])
def test_qsa_simd_prefill_covers_query_groups_up_to_16(change):
    B, H, KV, D, L, topk, block, dtype = {
        "group": (1, 8, 1, 256, 64, 512, 4, mx.bfloat16), "topk": (1, 24, 2, 256, 64, 256, 4, mx.bfloat16),
        "batch": (2, 24, 2, 256, 64, 512, 4, mx.bfloat16), "width": (1, 24, 2, 128, 64, 512, 4, mx.bfloat16),
        "dtype": (1, 24, 2, 256, 64, 512, 4, mx.float16), "block": (1, 24, 2, 256, 64, 512, 8, mx.bfloat16),
        "uneven": (1, 24, 5, 256, 64, 512, 4, mx.bfloat16), "wide_group": (1, 34, 2, 256, 64, 512, 4, mx.bfloat16),
        "bad_width": (1, 24, 2, 48, 64, 512, 4, mx.bfloat16), "bad_block": (1, 24, 2, 256, 64, 512, 6, mx.bfloat16),
        "fp32": (1, 24, 2, 256, 64, 512, 4, mx.float32), "rows": (1, 24, 2, 256, 63, 512, 4, mx.bfloat16),
    }.get(change, (1, 24, 2, 256, 64, 512, 4, mx.bfloat16))
    queries, keys = mx.zeros((B, H, L, D), dtype), mx.zeros((B, KV, 4096, D), dtype)
    covered = change not in ("uneven", "wide_group", "bad_width", "bad_block", "fp32", "rows")
    assert simd_prefill_supported(queries, keys, mx.zeros((B, L, topk), mx.int32), block) == covered


@pytest.mark.parametrize("heads, dim, dtype", [(16, 256, mx.bfloat16), (4, 128, mx.float16)])
def test_qsa_split_attention_matches_fp32_attention(heads, dim, dtype):
    for q, k, v, picks, ends in _probe_cases():
        q, k, v = (x[:, :, :, :dim].astype(dtype) for x in (q[:, :heads], k, v))
        k = mx.pad(k, [(0, 0), (0, 0), (0, 3), (1, 31)])[:, :, : k.shape[2], 1 : dim + 1]
        v = mx.pad(v, [(0, 0), (0, 0), (0, 3), (0, 33)])[:, :, : v.shape[2], :dim]
        across = mx.swapaxes(mx.contiguous(mx.swapaxes(v, 2, 3)), 2, 3)
        for sharp, values in ((1, v), (8, across)):
            queries = mx.pad((q * sharp).reshape(-1), [(1, 0)])[1:].reshape(q.shape) if sharp > 1 else q
            want = _fp32_prefill(queries, k, values, picks, ends, dim ** -0.5)
            _assert_rounding_close(split_attention(queries, k, values, picks, ends, dim ** -0.5), want, (heads, sharp))


@pytest.mark.parametrize("dim", [96, 256])
def test_qsa_split_attention_wide_rows_match_individual_rows(dim):
    q, k, v = (mx.random.normal(shape, key = mx.random.key(i)).astype(mx.bfloat16)
               for i, shape in enumerate(((1, 8, 8, dim), (1, 1, 67, dim), (1, 1, 67, dim))))
    ends = mx.array([[64, 65, 66, 67, 64, 67, 66, 65]], mx.int32)
    picks = mx.broadcast_to(mx.arange(16), (1, 8, 16))
    picks[:, -1] = -1
    out = split_attention(q, k, v, picks, ends, dim ** -0.5)
    assert mx.array_equal(out[:, :, -1], mx.broadcast_to(v[:, :, 64], (1, 8, dim))).item()
    for i in range(8):
        single = split_attention(q[:, :, i : i + 1], k, v, picks[:, i : i + 1], ends[:, i : i + 1], dim ** -0.5)
        assert mx.array_equal(out[:, :, i], single[:, :, 0]).item()


def test_qsa_split_attention_keeps_its_sums_over_a_masked_step():
    q, k, v = (mx.random.normal(shape, key = mx.random.key(i)).astype(mx.bfloat16)
               for i, shape in enumerate(((1, 16, 1, 256), (1, 2, 33, 256), (1, 2, 33, 256))))
    k = mx.concatenate([k[:, :, :32], 4 * k[:, :, 32:]], axis = 2)
    args = q, k, v, mx.arange(16)[None, None], mx.array([[33]], mx.int32), 256 ** -0.5
    _assert_rounding_close(split_attention(*args), _fp32_prefill(*args), "masked step")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_qsa_split_attention_gates_its_rows_as_the_ops_do(dtype):
    q, k, v = (mx.random.normal(shape, key = mx.random.key(i)).astype(dtype)
               for i, shape in enumerate(((1, 16, 16, 256), (1, 2, 64, 256), (1, 2, 64, 256))))
    args = q, k, v, mx.broadcast_to(mx.arange(16), (1, 16, 16)), mx.full((1, 16), 64, mx.int32), 256 ** -0.5
    gates = mx.arange(65536).astype(mx.uint16).view(dtype).reshape(1, 16, 16, 256)
    rows = split_attention(*args).transpose(0, 2, 1, 3)
    got = split_attention(*args, gate = mx.stack([rows, gates], axis = 3).reshape(1, 16, -1))
    assert got.shape == (1, 16, 16 * 256)
    got = got.reshape(gates.shape)
    same = mx.contiguous(got).view(mx.uint16) == mx.contiguous(rows * mx.sigmoid(gates)).view(mx.uint16)
    assert mx.all(mx.where(mx.isnan(gates), mx.isnan(got), same)).item()


def test_qsa_split_attention_rows_read_their_paths_past_the_prefix():
    past, paths, scale = 4097, [[0], [0, 1], [0, 1, 2], [0, 3]], 256 ** -0.5
    q = mx.random.normal((1, 16, 4, 256), key = mx.random.key(1)).astype(mx.bfloat16)
    k, v = (mx.random.normal((1, 2, past + 4, 256), key = mx.random.key(i)).astype(mx.bfloat16) for i in (2, 3))
    ends = mx.array([[past + len(path) for path in paths]], mx.int32)
    shared = mx.argsort(mx.random.uniform(shape = (past // 4,), key = mx.random.key(4)))[:510]
    picks = mx.stack([mx.sort(mx.concatenate([shared, mx.arange(past // 4, past // 4 + 2)]))] * 4)[None].astype(mx.int32)
    table = mx.array([path + [0] * (3 - len(path)) for path in paths], mx.int32)
    out = split_attention(q, k, v, picks, ends, scale, table, mx.array([past], mx.int32))
    for row, path in enumerate(paths):
        chain = [mx.concatenate([x[:, :, :past], mx.take(x, past + mx.array(path), axis = 2)], axis = 2) for x in (k, v)]
        alone = split_attention(q[:, :, path], *chain, picks[:, path], ends[:, path], scale)
        assert mx.array_equal(alone[:, :, -1], out[:, :, row]).item(), row


@pytest.mark.parametrize("change", [None, "group", "width", "batch", "wide_group", "odd_width", "block", "fp32"])
def test_qsa_split_attention_covers_query_groups_up_to_8(change):
    B, H, KV, D, block, dtype = {
        "group": (1, 8, 1, 256, 4, mx.bfloat16), "width": (1, 16, 2, 64, 4, mx.float16), "batch": (2, 16, 2, 256, 4, mx.bfloat16),
        "wide_group": (1, 24, 2, 256, 4, mx.bfloat16), "odd_width": (1, 16, 2, 80, 4, mx.bfloat16),
        "block": (1, 16, 2, 256, 8, mx.bfloat16), "fp32": (1, 16, 2, 256, 4, mx.float32),
    }.get(change, (1, 16, 2, 256, 4, mx.bfloat16))
    queries, keys = mx.zeros((B, H, 4, D), dtype), mx.zeros((B, KV, 4096, D), dtype)
    assert split_attention_supported(queries, keys, keys, block) == (change in (None, "group", "width"))


@pytest.mark.parametrize("dim, kv, gqa", [(64, 2, 1), (128, 2, 4), (256, 2, 8)])
def test_qsa_split_attention_nax_multi_split_tail_and_fallback(monkeypatch, dim, kv, gqa):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import attention, inference, nax

    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    H, L, klen, topk = kv * gqa, 6, 307, 64  # topk % 32 == 0 with 3-token tail block across 2 splits
    q = mx.random.normal((1, H, L, dim), key = mx.random.key(dim + 1)).astype(mx.bfloat16)
    k = mx.random.normal((1, kv, klen, dim), key = mx.random.key(dim + 2)).astype(mx.bfloat16)
    v = mx.random.normal((1, kv, klen, dim), key = mx.random.key(dim + 3)).astype(mx.bfloat16)
    ends = mx.array([[304, 305, 306, 307, 305, 307]], mx.int32)
    picks = mx.stack([mx.arange(topk, dtype = mx.int32) + (i % 5) for i in range(L)])[None]
    want = _fp32_prefill(q, k, v, picks, ends, dim ** -0.5)
    calls, real_nax = [], attention._nax_split_kernel()
    assert real_nax is not None
    has_nax = nax.nax_available()
    with monkeypatch.context() as patch:
        def _wrapped_nax(*args, **kwargs):
            calls.append(dict(kwargs.get("template", ())))
            return real_nax(*args, **kwargs)
        patch.setattr(attention, "_nax_split_kernel", lambda: _wrapped_nax)
        q_unaligned = mx.pad(q.reshape(-1), [(1, 0)])[1:].reshape(q.shape)
        got = split_attention(q_unaligned, k, v, picks, ends, dim ** -0.5)
        _assert_rounding_close(got, want, (dim, kv, gqa))
        assert (len(calls) == 1 and calls[0]["SPLITS"] == 2) if has_nax else not calls
        # Out-of-range tail positions past kL and masked NaN values (including unselected row 0) must not leak.
        z_q = mx.zeros((1, H, 1, dim), mx.bfloat16)
        z_k = mx.zeros((1, kv, 5, dim), mx.bfloat16)
        z_v = mx.concatenate([mx.zeros((1, kv, 4, dim), mx.bfloat16), mx.ones((1, kv, 1, dim), mx.bfloat16)], axis = 2)
        calls.clear()
        out_oob = split_attention(z_q, z_k, z_v, mx.zeros((1, 1, 1), mx.int32), mx.array([[7]], mx.int32), dim ** -0.5)
        assert mx.allclose(out_oob.astype(mx.float32), mx.array(0.2, mx.float32), atol = 0.01).item()
        out_past = split_attention(z_q, z_k, z_v, mx.ones((1, 1, 1), mx.int32), mx.array([[8]], mx.int32), dim ** -0.5, rows = mx.zeros((1, 1), mx.int32), past = mx.array([9], mx.int32))
        assert mx.allclose(out_past.astype(mx.float32), mx.array(1.0, mx.float32), atol = 0.01).item()
        assert bool(calls) == has_nax
        calls.clear()
        if has_nax:
            nan_row0_v = mx.concatenate([mx.full((1, kv, 4, dim), float("nan"), mx.bfloat16), mx.ones((1, kv, 5, dim), mx.bfloat16)], axis = 2)
            out_nan = split_attention(z_q, mx.zeros((1, kv, 9, dim), mx.bfloat16), nan_row0_v, mx.ones((1, 1, 1), mx.int32), mx.array([[9]], mx.int32), dim ** -0.5)
            assert mx.allclose(out_nan.astype(mx.float32), mx.array(1.0, mx.float32), atol = 0.01).item()
            assert len(calls) == 1
            calls.clear()
        with monkeypatch.context() as off:
            off.setenv("UNSLOTH_MLX_NAX", "0")
            got_off = split_attention(q_unaligned, k, v, picks, ends, dim ** -0.5)
            _assert_rounding_close(got_off, want, (dim, "nax_off"))
            assert not calls
            if has_nax:
                _assert_rounding_close(split_attention(q_unaligned, k, v, picks, ends, dim ** -0.5, use_nax = True), want, (dim, "pin_on"))
                assert len(calls) == 1
                calls.clear()
            with monkeypatch.context() as no_hw:
                no_hw.setattr(nax, "_nax_gpu", lambda: False)
                _assert_rounding_close(split_attention(q_unaligned, k, v, picks, ends, dim ** -0.5, use_nax = True), want, (dim, "no_hw"))
                assert not calls
        got_back = split_attention(q_unaligned, k, v, picks, ends, dim ** -0.5)
        _assert_rounding_close(got_back, want, (dim, "nax_on"))
        assert bool(calls) == has_nax
        calls.clear()
        sel_off = SimpleNamespace(block_size = 4, split = True, split_nax = False, selected_blocks = picks, query_ends = ends, rows = None, past = None)
        _assert_rounding_close(inference._qsa_tree_attention(q_unaligned, k, v, dim ** -0.5, sel_off), want, (dim, "pin_off"))
        assert not calls
        got_f16 = split_attention(q.astype(mx.float16), k.astype(mx.float16), v.astype(mx.float16), picks, ends, dim ** -0.5)
        _assert_rounding_close(got_f16, _fp32_prefill(q.astype(mx.float16), k.astype(mx.float16), v.astype(mx.float16), picks, ends, dim ** -0.5), (dim, "f16"))
        assert not calls

@pytest.mark.parametrize("dtype, heads, kv_heads, dim", [(mx.bfloat16, 16, 2, 256), (mx.bfloat16, 8, 1, 128), (mx.bfloat16, 4, 4, 64)])
def test_tree_attention_rows_are_their_paths_own_and_near_fp32(dtype, heads, kv_heads, dim):
    assert tree_attention_matches(dtype, heads, kv_heads, dim)


@pytest.mark.parametrize("change", [None, "batch", "rows", "prefix", "group", "dim"])
def test_tree_attention_covers_one_dense_draft_tree(change):
    B, H, KV, L, D, prefix = {"batch": (2, 16, 2, 8, 256, 1024), "rows": (1, 16, 2, 17, 256, 1024), "prefix": (1, 16, 2, 8, 256, 4097),
                              "group": (1, 32, 2, 8, 256, 1024), "dim": (1, 16, 2, 8, 80, 1024)}.get(change, (1, 16, 2, 16, 256, 4096))
    queries, keys = mx.zeros((B, H, L, D), mx.bfloat16), mx.zeros((B, KV, prefix + L, D), mx.bfloat16)
    assert tree_attention_supported(queries, keys, keys, mx.zeros((L, L), mx.int32)) == (change is None)


def test_invariant_attention_rows_are_their_one_row_calls_and_near_fp32():
    if not invariant_attention_available():
        pytest.skip("needs an Apple GPU")
    probe_invariant_attention()
    attention.probe_batch_attention()


def test_batch_attention_keeps_each_span_inside_the_sliced_cache(monkeypatch):
    q = mx.zeros((3, 8, 1, 64), mx.float16)
    k = mx.broadcast_to(mx.arange(600).astype(q.dtype)[None, None, :, None], (3, 1, 600, 64))
    pads, lag = (300, 100, 137), (200, 50, 12)
    calls = []

    def launch(*, inputs, **kwargs):
        calls.append(inputs)
        return (q, q)

    monkeypatch.setattr(attention, "_invariant_kernels", lambda *a, **kw: (launch,) * 3)
    attention.invariant_attention(q, k, k, 0.125, pads=pads, lag=lag)
    prefix, tail, reduce = calls
    view = prefix[1]
    assert tail[1] is view and reduce[-1] == view.shape[2]
    for i, (pad, shift) in enumerate(zip(pads, lag)):
        first = prefix[-1][i].item()
        end = first + view.shape[2] - prefix[-2][i].item()
        assert 0 <= first < end <= view.shape[2]
        assert mx.array_equal(view[i, :, first:end], k[i, :, pad-shift:600-shift]).item()


def test_wide_half_attention_preserves_every_tree_row(monkeypatch):
    from unsloth_zoo.mlx import attention
    if not nax.nax_available():
        pytest.skip("needs tensor units")
    kernels, calls = attention._invariant_kernels, []
    monkeypatch.setattr(attention, "_invariant_kernels", lambda *args: calls.append(args) or kernels(*args))
    attention.probe_invariant_half_attention()
    assert calls.count((True, True)) == 16


def test_draft_attention_follows_stock_over_a_window_read_in_place():
    if not invariant_attention_available():
        pytest.skip("needs an Apple GPU")
    probe_draft_attention()


@pytest.mark.parametrize("change", [None, "batch", "block_heads", "block_dim", "block_values", "block_dtype"])
def test_draft_attention_covers_a_lone_batch_with_matching_block_keys(change):
    q, k = mx.zeros((2 if change == "batch" else 1, 32, 8, 128), mx.bfloat16), mx.zeros((1, 8, 100, 128), mx.bfloat16)
    block = mx.zeros((1, 4 if change == "block_heads" else 8, 12, 64 if change == "block_dim" else 128),
                     mx.float16 if change == "block_dtype" else mx.bfloat16)
    values = block[:, :, :-1] if change == "block_values" else block
    if change == "batch":
        k = mx.zeros((2, 8, 100, 128), mx.bfloat16)
    assert draft_attention_supported(q, k, k, block, values) == (change is None)


@pytest.mark.parametrize("tensor_units, nax_on, apple, expected", [
    (True, True, True, True), (True, False, True, False), (False, False, True, True), (False, False, False, False)])
def test_invariant_attention_runs_on_apple_gpus_and_honors_the_nax_switch_on_tensor_units(
        monkeypatch, tensor_units, nax_on, apple, expected):
    monkeypatch.setattr(nax, "_nax_gpu", lambda: tensor_units)
    monkeypatch.setattr(nax, "nax_available", lambda: nax_on)
    monkeypatch.setattr(nax, "_gpu_generation", lambda: 15 if apple else None)
    assert invariant_attention_available() is expected


@pytest.mark.parametrize("change", [None, "group", "width", "fp16", "dtypes", "rows", "batch", "heads", "values", "dim"])
def test_invariant_attention_covers_kv_cache_layouts(change):
    shapes = {"group": (1, 12, 3), "rows": (1, 24, 4, 4), "batch": (2, 24, 4, 4096)}.get(change, (1, 24, 4))
    B, H, KV, N = (*shapes, 4096)[:4]
    D = {"width": 128, "dim": 96}.get(change, 256)
    dtype = mx.float16 if change == "fp16" else mx.bfloat16
    q = mx.zeros((B, H, 5, D), dtype)
    k = mx.zeros((B if change != "batch" else 1, KV if change != "heads" else 5, N, D), dtype)
    v = k.astype(mx.float16) if change == "dtypes" else k[:, :, :-1] if change == "values" else k
    covered = change in (None, "group", "width", "fp16")
    assert invariant_attention_supported(q, k, v) == covered


_REFUSED_LAUNCHES = {
    "d256_rows": ("float16", 24, 4, 5, 4096, 256),
    "d512_decode": ("float16", 16, 2, 1, 2048, 512),
    "d512_decode_fp32": ("float32", 16, 2, 1, 2048, 512),
}
_LAUNCH = """
import sys, mlx.core as mx
dtype, HQ, HKV, L, S, D = sys.argv[1], *map(int, sys.argv[2:7])
q = mx.random.normal((1, HQ, L, D), key=mx.random.key(0)).astype(getattr(mx, dtype))
k, v = (mx.random.normal((1, HKV, S, D), key=mx.random.key(i)).astype(q.dtype) for i in (1, 2))
out = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5)
want = mx.fast.scaled_dot_product_attention(*(x.astype(mx.float32) for x in (q, k, v)), scale=D ** -0.5, mask=mx.ones((1, 1, 1, 1), dtype=mx.bool_))
print("MAXERR", mx.abs(out.astype(mx.float32) - want).max().item())
"""


@pytest.mark.parametrize("case", sorted(_REFUSED_LAUNCHES))
def test_launches_mlx_0_32_4_refused_on_m1_m2_run_on_stock(case):
    # mlx 0.32.5 falls back where a kernel exceeds M1/M2 thread limits (ml-explore/mlx#4708, #4719), so zoo routes none.
    import subprocess

    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    stock = subprocess.run([sys.executable, "-c", _LAUNCH, *map(str, _REFUSED_LAUNCHES[case])], capture_output=True,
                           text=True, timeout=120)
    assert stock.returncode == 0, (nax._gpu_architecture(), stock.stderr[-2000:])
    assert float(stock.stdout.split("MAXERR")[-1]) <= (1e-4 if case.endswith("fp32") else 2e-3), stock.stdout


@pytest.mark.parametrize("kernel", ["shape_generic", "per_shape"])
def test_inkling_banded_mask_trains_through_its_metal_kernel(kernel, monkeypatch):
    import importlib
    from unsloth_zoo.mlx import attention, utils
    language = pytest.importorskip("mlx_vlm.models.inkling.language")
    native = language.banded_additive_mask
    native = getattr(native, "_unsloth_sparse_attention_original", native)
    consumers = [language] + [importlib.import_module(path) for path in ("mlx_vlm.models.inkling2.language",)
                              if importlib.util.find_spec(path.rsplit(".", 1)[0])]
    for consumer in consumers:
        monkeypatch.setattr(consumer, "banded_additive_mask", native)
    B, LQ, H, D, E, S = 2, 5, 3, 4, 4, 9
    rel, proj = mx.random.normal((B, LQ, H, D)), mx.random.normal((D, E))
    if kernel == "shape_generic":
        args, kwargs = (S - LQ, S, 0, E), {"left_padding": mx.array([0, 2]), "shape_ref": mx.zeros((B, H, S, D))}
    else:
        args, kwargs = (0, S, 3, E), {}
    cotangent = mx.random.normal((B, H, LQ, S))
    with monkeypatch.context() as m:
        m.setattr(mx.metal, "is_available", lambda: False)
        _, want = mx.vjp(lambda r, p: native(r, p, *args, **kwargs), (rel, proj), (cotangent,))
    utils.acquire_mlx_training_patches()
    try:
        trained = language.banded_additive_mask
        assert all(c.banded_additive_mask is trained is not native for c in consumers)
        assert mx.array_equal(trained(rel, proj, *args, **kwargs), native(rel, proj, *args, **kwargs)).item()
        _, got = mx.vjp(lambda r, p: trained(r, p, *args, **kwargs), (rel, proj), (cotangent,))
    finally:
        utils.release_mlx_training_patches()
    for g, w in zip(got, want):
        assert mx.allclose(g, w, atol=1e-4).item()


@pytest.fixture
def banded_case(monkeypatch, request):
    from types import SimpleNamespace

    from unsloth_zoo.mlx import attention, compile as patches, inference, utils

    language = pytest.importorskip("mlx_vlm.models.inkling2.language")
    producer = pytest.importorskip("mlx_vlm.models.inkling.language")
    if not hasattr(language.Attention, "_attention"):
        pytest.skip("the banded guard bypass targets mlx-vlm 0.8.5's tiled attention")
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", attention._NATIVE_SDPA)
    monkeypatch.setattr(mx.fast, "_unsloth_safe_sdpa_mask_patch", False, raising = False)
    for attr in ("_FUSED_NATIVE_SDPA", "_GUARDED_SDPA", "_FUSED_GUARDED_SDPA"):
        monkeypatch.setattr(attention, attr, None)
    monkeypatch.delenv("UNSLOTH_MLX_PROVEN_BANDED_MASK", raising = False)
    monkeypatch.setenv("UNSLOTH_MLX_INKLING2_ATTN", "0")
    monkeypatch.setattr(inference, "_RELATIVE_VERDICTS", {})
    monkeypatch.setattr(inference, "_BANDED_MASK_VERDICTS", {})

    head_dim = getattr(request, "param", 32)
    hidden_size = 2 * head_dim
    config = language.TextConfig.from_dict(dict(
        hidden_size = hidden_size, num_attention_heads = 2, num_key_value_heads = 1, head_dim = head_dim,
        swa_num_attention_heads = 2, swa_num_key_value_heads = 1, swa_head_dim = head_dim,
        sliding_window_size = 4, rel_extent = 8, d_rel = 4, log_scaling_n_floor = None,
    ))
    layer = language.Attention(config, 5)
    layer.eval()
    layer.rel_proj = mx.ones((4, 8))
    layer.sink_proj = lambda x: mx.full((*x.shape[:2], 2), -mx.inf, x.dtype)

    def heads(x, k, v):
        batch, tokens = x.shape[:2]
        return (x.reshape(batch, tokens, 2, head_dim), x[..., None, :head_dim], x[..., None, head_dim:],
                mx.full((batch, tokens, 2, 4), -mx.inf, x.dtype))

    layer._prepare_heads = heads
    original = vars(type(layer))["_attention"]
    checks, delegates = [], []
    isfinite = mx.isfinite
    select = attention._unmasked_rows_dispatch

    def track_guard(mask):
        checks.append(mask)
        return isfinite(mask)

    @functools.cache
    def tracked(delegate):
        def run(*args, **kwargs):
            delegates.append(delegate)
            return delegate(*args, **kwargs)

        return run

    def track_dispatch(current):
        return None if (delegate := select(current)) is None else tracked(delegate)

    monkeypatch.setattr(mx, "isfinite", track_guard)
    monkeypatch.setattr(attention, "_unmasked_rows_dispatch", track_dispatch)

    def install(order = "guard-only"):
        if order == "fused-first":
            attention.install_fused_attention()
        inner = mx.fast.scaled_dot_product_attention
        patches._install_safe_fused_sdpa_mask_patches()
        if order == "guard-first":
            attention.install_fused_attention()
        return inner

    def inputs(size = 9, dtype = mx.bfloat16, tokens = 2, padding = (1, 0), batch = 2):
        x = mx.random.normal((batch, tokens, hidden_size), key = mx.random.key(21)).astype(dtype)
        history = tuple(mx.random.normal((batch, 1, size - tokens, head_dim), key = mx.random.key(seed)).astype(dtype)
                        for seed in (22, 23))
        cache = SimpleNamespace(
            left_padding = None if padding is None else mx.array(padding),
            update_and_fetch = lambda k, v: tuple(
                mx.concatenate([past.astype(current.dtype), current], axis = 2) for past, current in zip(history, (k, v))
            ),
        )
        return x, (cache, None)

    def stock(target, x, cache):
        routed = vars(language.Attention)["_attention"]
        language.Attention._attention = original
        try:
            return target(x, cache = cache)
        finally:
            language.Attention._attention = routed

    def exercise(bypass, target = layer, **geometry):
        # `bypass` is True for every query tile, False for none, or the number of leading tiles proven.
        x, cache = inputs(**geometry)
        checks.clear()
        expected = stock(target, x, cache)
        tiles = len(checks)
        delegates.clear()
        checks.clear()
        actual = target(x, cache = cache)
        skipped = tiles if bypass is True else int(bypass)
        assert len(delegates) == skipped
        assert len(checks) == tiles - skipped
        assert actual.dtype == expected.dtype
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()
        return actual

    return SimpleNamespace(
        layer = layer, language = language, producer = producer, inference = inference, attention = attention,
        utils = utils, install = install, exercise = exercise, inputs = inputs, original = original, stock = stock,
        guards = checks, delegates = delegates,
    )


_BANDED_SDPA_CASES = (
    pytest.param(32, 2, id = "d32-short"),
    pytest.param(128, 2, id = "d128-short"),
    pytest.param(128, 9, id = "d128-prefill"),
)


@pytest.mark.parametrize("banded_case,tokens", _BANDED_SDPA_CASES, indirect = ["banded_case"])
@pytest.mark.parametrize("order", ["guard-only", "guard-first", "fused-first"])
def test_banded_inference_bypasses_the_installed_guard(banded_case, order, tokens):
    case = banded_case
    attention = case.attention
    inner = case.install(order)
    guarded = mx.fast.scaled_dot_product_attention
    with case.inference.proven_banded_attention(case.layer):
        case.exercise(True, tokens = tokens, size = tokens + 7)
        delegate, = case.delegates
        if order == "guard-first":
            assert guarded is attention._FUSED_GUARDED_SDPA[0]
            assert delegate.__wrapped__ is attention._NATIVE_SDPA
        else:
            assert delegate is inner
            assert (delegate is attention._NATIVE_SDPA if order == "guard-only"
                    else delegate.__wrapped__ is attention._NATIVE_SDPA)
    assert mx.fast.scaled_dot_product_attention is guarded
    case.exercise(False, tokens = tokens, size = tokens + 7)


@pytest.fixture
def banded_training_case(banded_case, monkeypatch):
    case = banded_case
    case.install()
    native = inspect.unwrap(case.producer.banded_additive_mask)
    for module in (case.language, case.producer):
        monkeypatch.setattr(module, "banded_additive_mask", native)
    return case


@pytest.mark.parametrize("tokens", [1, 2])
def test_banded_inference_opens_after_training(banded_training_case, monkeypatch, tokens):
    case = banded_training_case
    case.utils.acquire_mlx_training_patches()
    case.utils.release_mlx_training_patches()
    fused, sink_mask = [], case.attention.banded_mask_with_sink
    monkeypatch.setattr(case.attention, "banded_mask_with_sink", lambda *a: fused.append(1) or sink_mask(*a))

    with case.inference.proven_banded_attention(case.layer):
        assert vars(type(case.layer))["_attention"] is not case.original
        for size in (257, 263):
            case.exercise(True, tokens = tokens, size = size)
    assert len(fused) == (2 if tokens == 1 else 0)


def test_banded_inference_preserves_an_existing_scope(banded_training_case):
    case = banded_training_case
    with case.inference.proven_banded_attention(case.layer):
        case.exercise(True)
        case.utils.acquire_mlx_training_patches()
        case.utils.release_mlx_training_patches()
        case.exercise(True)


def test_banded_inference_opens_during_training_in_another_thread(banded_training_case):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    case = banded_training_case
    with ThreadPoolExecutor(max_workers=1) as trainer, ExitStack() as scope:
        trainer.submit(case.utils.acquire_mlx_training_patches).result()
        try:
            scope.enter_context(case.inference.proven_banded_attention(case.layer))
            assert vars(type(case.layer))["_attention"] is not case.original
        finally:
            trainer.submit(case.utils.release_mlx_training_patches).result()
        case.exercise(True)


@pytest.mark.parametrize("change", ["replacement", "wrapper"])
def test_banded_inference_refuses_a_foreign_builder(banded_training_case, monkeypatch, change):
    case = banded_training_case
    case.utils.acquire_mlx_training_patches()
    case.utils.release_mlx_training_patches()
    trained = case.language.banded_additive_mask

    def foreign(*args, **kwargs):
        return trained(*args, **kwargs)

    if change == "wrapper":
        foreign = functools.wraps(trained)(foreign)
    with case.inference.proven_banded_attention(case.layer):
        case.exercise(True)
        monkeypatch.setattr(case.language, "banded_additive_mask", foreign)
        case.exercise(False)
    with case.inference.proven_banded_attention(case.layer):
        assert vars(type(case.layer))["_attention"] is case.original


@pytest.mark.parametrize("banded_case,tokens,tiled", [(32, 2, False), (128, 9, False), (128, 9, True)], indirect = ["banded_case"])
@pytest.mark.parametrize("sink", [-math.inf, math.nan, math.inf])
@pytest.mark.parametrize("padding", [(1, 0), None])
def test_banded_inference_proves_the_bound_mask(banded_case, monkeypatch, sink, padding, tokens, tiled):
    case = banded_case
    case.install()
    if tiled:  # four bf16 query rows per tile: 9 rows run as 4, 4 and a one-row last tile
        monkeypatch.setattr(case.language, "_ATTENTION_TILE_BYTES", 4 * 2 * 2 * (tokens + 8) * 2)
    case.layer.sink_proj = lambda x: mx.full((*x.shape[:2], 2), sink, x.dtype)
    with case.inference.proven_banded_attention(case.layer):
        case.exercise(True, padding = padding, tokens = tokens, size = tokens + 7)
        assert len(case.delegates) == (3 if tiled else 1)
        if tokens == 2:
            case.exercise(True, padding = padding, dtype = mx.float32, tokens = 1)
        case.layer.sliding = 4
        case.exercise(True, padding = padding, tokens = tokens, size = max(5, tokens))


def test_banded_inference_guarded_fallbacks_match_stock(banded_case, monkeypatch):
    case = banded_case
    layer = case.layer
    case.install()
    with case.inference.proven_banded_attention(layer):
        assert (case.exercise(False, size = 8)[1, -1] == 0).all().item()
        with monkeypatch.context() as patch:
            # Three rows per tile: only the last of 3, 3, 2 holds the unproven final query.
            patch.setattr(case.language, "_ATTENTION_TILE_BYTES", 3 * 2 * 2 * 9 * 2)
            assert (case.exercise(2, tokens = 8, size = 8)[1, -1] == 0).all().item()
        with monkeypatch.context() as patch:
            patch.setattr(layer, "sliding", 4)
            assert (case.exercise(False, dtype = mx.float16)[1, -1] == 0).all().item()
        case.exercise(False, padding = (1,))
        layer.train()
        case.exercise(False)
        layer.eval()
        for obj, name in ((case.language, "banded_additive_mask"), (case.producer, "_mask_v2_kernel"),
                          (mx, "concatenate"), (mx.fast, "scaled_dot_product_attention")):
            with monkeypatch.context() as patch:
                calls = []
                original = getattr(obj, name)

                def rebound(*args, **kwargs):
                    calls.append(1)
                    return original(*args, **kwargs)

                patch.setattr(obj, name, rebound)
                case.exercise(False)
                assert calls
        with monkeypatch.context() as patch:
            patch.setenv("UNSLOTH_MLX_PROVEN_BANDED_MASK", "0")
            case.exercise(False)
        with monkeypatch.context() as patch:
            heads = layer._prepare_heads

            def wider_heads(*args):
                q, k, v, rel = heads(*args)
                return q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), rel

            patch.setattr(layer, "_prepare_heads", wider_heads)
            case.exercise(False)
            patch.setattr(layer, "sink_proj", lambda x: mx.zeros((*x.shape[:2], 2), mx.float32))
            case.exercise(False)
        with monkeypatch.context() as patch:
            # A cache callback can leave inference mode after the route has admitted the call.
            class Flipping:
                def __init__(self, inner):
                    self.update_and_fetch = inner.update_and_fetch
                    self.padding = inner.left_padding

                @property
                def left_padding(self):
                    layer.train()
                    return self.padding

            x, (inner, _) = case.inputs()
            cache = (Flipping(inner), None)
            expected = case.stock(layer, x, cache)
            layer.eval()
            case.guards.clear()
            case.delegates.clear()
            actual = layer(x, cache = cache)
            assert case.guards and not case.delegates
            assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()
            layer.eval()

    training = [False]
    monkeypatch.setattr(case.utils, "mlx_training_patches_active", lambda: training[0])
    with case.inference.proven_banded_attention(layer):
        case.exercise(True)
        training[0] = True
        case.exercise(False)


@pytest.mark.parametrize("binding", ["builder", "roundup", "caller"])
def test_banded_inference_refuses_replaced_code(banded_case, monkeypatch, binding):
    case = banded_case
    case.install()
    inference = case.inference
    builder = inspect.unwrap(case.language.banded_additive_mask)
    functions = {"builder": builder, "roundup": case.producer._rup, "caller": case.original}
    live = functions[binding]

    def builder(rel, proj, q_offset, size, sliding, extent, left_padding = None, shape_ref = None):
        batch, tokens, heads, _ = rel.shape
        return mx.full((batch, heads, tokens, size), -mx.inf, rel.dtype)

    def roundup(size, multiple):
        return ((size + multiple - 1) // multiple + 1) * multiple

    def caller(self, q, k, v, r, sinks, kv):
        return q + 1

    with inference.proven_banded_attention(case.layer):
        case.exercise(True)
    for function in functions.values():   # cached fingerprints of the stock code, which a replaced body must not reuse
        inference._ast_fingerprint(function)
    stock = live.__code__
    replacement = locals()[binding].__code__.replace(co_filename = stock.co_filename, co_firstlineno = stock.co_firstlineno)
    monkeypatch.setattr(live, "__code__", replacement)
    with inference.proven_banded_attention(case.layer):
        actual = case.exercise(False)
        assert vars(type(case.layer))["_attention"] is case.original
        if binding == "builder":
            assert (actual == 0).all().item()


def test_known_attention_struct_exports(banded_case, monkeypatch):
    kernels = pytest.importorskip("mlx_vlm.models.inkling2.kernels")
    inference = banded_case.inference
    export = mx.export_function

    def changed_export(callback, *args):
        def inspect(node):
            if node.get("name") == "CustomKernel":
                args = node["arguments"]
                node["arguments"] = [*(args[:-1] if args[-1] == [] else args), *suffix]
            callback(node)
        export(inspect, *args)

    monkeypatch.setattr(mx, "export_function", changed_export)
    for suffix, expected in (([], True), ([[]], True), ([["payload"]], False), ([[], []], False)):
        assert inference._known_banded_kernel.__wrapped__(banded_case.producer._mask_v2_kernel) is expected
        assert inference._known_head_kernel_export.__wrapped__(kernels._attention_head_kernel()) is expected


@pytest.mark.parametrize("change", ["missing-field", "abi", "source"])
def test_banded_inference_refuses_an_unknown_kernel_export(banded_case, monkeypatch, change):
    case = banded_case
    case.install()
    known = case.inference._known_banded_kernel
    export = mx.export_function

    def changed_export(callback, *args):
        def inspect(record):
            if record.get("name") == "CustomKernel":
                record = dict(record)
                if change == "missing-field":
                    del record["arguments"]
                else:
                    record["arguments"] = [*record["arguments"], None]
            callback(record)
        export(inspect, *args)

    known.cache_clear()
    try:
        if change == "source":
            source = case.producer._MASK_V2_SRC.replace("(T)(-1e30f)", "(T)(-INFINITY)")
            kernel = mx.fast.metal_kernel(
                name = "inkling_banded_mask_v2", input_names = ["rel", "proj", "kshape", "q_offset"],
                output_names = ["out"], source = source, ensure_row_contiguous = False,
            )
            monkeypatch.setattr(case.producer, "_mask_v2_kernel", kernel)
        else:
            monkeypatch.setattr(mx, "export_function", changed_export)
        with case.inference.proven_banded_attention(case.layer):
            assert vars(type(case.layer))["_attention"] is case.original
            case.exercise(False)
    finally:
        known.cache_clear()


def test_banded_inference_serves_only_its_layers_and_compiles_alike(banded_case):
    import copy

    case = banded_case
    case.install()
    layer, original = case.layer, case.original
    cls = type(layer)

    class Other(cls):
        def _attention(self, *args):
            return super()._attention(*args)

    foreign = copy.copy(layer)
    foreign.__class__ = Other
    x, _ = case.inputs(tokens = 9)
    baseline = mx.compile(lambda a: layer(a))(x)
    mx.eval(baseline)
    with case.inference.proven_banded_attention(layer):
        case.exercise(False, target = copy.copy(layer))
        case.exercise(False, target = foreign)
        with case.inference.proven_banded_attention(layer):
            case.exercise(True)
        case.exercise(True)
        case.guards.clear()
        case.delegates.clear()
        compiled = mx.compile(lambda a: layer(a))(x)
        assert case.delegates and not case.guards
        assert mx.array_equal(compiled.view(mx.uint8), baseline.view(mx.uint8)).item()
    assert vars(cls)["_attention"] is original
    case.exercise(False)


def test_banded_inference_follows_resident_scopes(banded_case):
    case = banded_case
    case.install()
    inference, layer = case.inference, case.layer
    inference.serve_inference_only(layer)
    try:
        with inference.inference_scopes(layer):
            case.exercise(True)
        case.exercise(True)  # kept entered between generations
        inference.invalidate_inference_scopes(layer)
        case.exercise(False)
    finally:
        inference.release_inference_only(layer)
    assert vars(type(layer))["_attention"] is case.original


@pytest.mark.parametrize("banded_case", [128], indirect = True)
def test_banded_inference_leaves_packed_caches_on_stock(banded_case):
    from mlx_vlm.models.cache import QuantizedKVCache

    case = banded_case
    case.install()
    x, _ = case.inputs(tokens = 9)
    with case.inference.proven_banded_attention(case.layer):
        expected = case.stock(case.layer, x, (QuantizedKVCache(group_size = 64, bits = 8), None))
        case.delegates.clear()
        actual = case.layer(x, cache = (QuantizedKVCache(group_size = 64, bits = 8), None))
    assert not case.delegates
    assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()


@pytest.mark.parametrize("banded_case", [128], indirect = True)
def test_banded_inference_skips_guard_for_clipped_sliding_decode(banded_case, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from mlx_vlm.models.cache import QuantizedKVCache

    case = banded_case
    language, inference = case.language, case.inference
    case.install()
    orig_call = vars(language.Attention)["__call__"]
    orig_prepare = vars(language.Attention)["_prepare_heads"]

    def make_layer(layer_idx, *, loop = False, d_rel = 16, sliding = 8, n_floor = None,
                   head_dim = 128, dtype = mx.bfloat16, proj_val = 0.25):
        cfg = language.TextConfig.from_dict(dict(
            hidden_size = 2 * head_dim, num_hidden_layers = 12, n_layers_per_attn_res_block = 6,
            num_attention_heads = 2, num_key_value_heads = 1, head_dim = head_dim,
            swa_num_attention_heads = 2, swa_num_key_value_heads = 1, swa_head_dim = head_dim,
            sliding_window_size = sliding, rel_extent = sliding, d_rel = d_rel,
            log_scaling_n_floor = n_floor, use_value_norm_no_gamma = True,
            loop_config = dict(core_start = 6, core_end = 12, num_passes = 1, gate_rank = 4) if loop else None,
        ))
        layer = language.Attention(cfg, layer_idx)
        layer.set_dtype(dtype)
        layer.rel_proj = mx.full((d_rel, sliding), proj_val, dtype)
        layer.sink_proj = lambda x: mx.full((*x.shape[:2], 2), -mx.inf, x.dtype)
        layer.eval()
        mx.eval(layer.parameters())
        return layer

    def call_inputs(size = 8, dtype = mx.bfloat16, batch = 1, padding = None, head_dim = 128, tokens = 1):
        x = mx.random.normal((batch, tokens, 2 * head_dim), key = mx.random.key(31)).astype(dtype)
        history = tuple(mx.random.normal((batch, 1, size - tokens, head_dim), key = mx.random.key(seed)).astype(dtype)
                        for seed in (32, 33))
        cache = SimpleNamespace(
            offset = size - tokens,
            left_padding = None if padding is None else mx.array(padding),
            update_and_fetch = lambda k, v: tuple(
                mx.concatenate([past.astype(cur.dtype), cur], axis = 2) for past, cur in zip(history, (k, v))
            ),
        )
        return x, (cache, None)

    def check(layer, bypass, setup = None, **kw):
        kw.setdefault("head_dim", layer.head_dim)
        x, cache = call_inputs(**kw)
        if setup is not None:
            setup()
        case.guards.clear()
        expected = case.stock(layer, x, cache)
        assert case.guards
        if setup is not None:
            setup()
        case.guards.clear()
        case.delegates.clear()
        actual = layer(x, cache = cache)
        assert len(case.delegates) == int(bypass)
        assert len(case.guards) == int(not bypass)
        assert actual.dtype == expected.dtype
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()
        return actual

    sliding_loop = make_layer(0, loop = True)
    sliding_plain = make_layer(0, loop = False)
    sliding_f32 = make_layer(0, loop = False, dtype = mx.float32, proj_val = -0.25)
    sliding_d32 = make_layer(0, loop = False, head_dim = 32)
    global_scaled = make_layer(5, loop = False, n_floor = 8192)
    global_unscaled = make_layer(5, loop = False, n_floor = None)
    training = [False]
    monkeypatch.setattr(case.utils, "mlx_training_patches_active", lambda: training[0])
    host_checks = []
    orig_bounded = inference._bounded_proj_col0
    monkeypatch.setattr(inference, "_bounded_proj_col0", lambda *a: host_checks.append(1) or orig_bounded(*a))
    with inference.proven_banded_attention(sliding_loop), inference.proven_banded_attention(sliding_plain), \
            inference.proven_banded_attention(sliding_f32), inference.proven_banded_attention(sliding_d32), \
            inference.proven_banded_attention(global_scaled), inference.proven_banded_attention(global_unscaled):
        check(sliding_loop, True, size = 8, batch = 1, padding = None)
        check(sliding_loop, True, size = 4, batch = 1, padding = None)
        check(sliding_loop, False, size = 8, tokens = 4, batch = 1, padding = None)
        check(sliding_plain, False, size = 8, tokens = 8, batch = 1, padding = None)
        check(sliding_plain, True, size = 8, batch = 2, padding = (1, 0))
        check(sliding_plain, True, size = 8, batch = 2, padding = (8, 0))
        check(global_unscaled, True, size = 8, batch = 1)
        check(sliding_f32, True, size = 8, dtype = mx.float32, batch = 1)
        sliding_f32.rel_proj[1, 0] = -mx.inf
        check(sliding_f32, False, size = 8, dtype = mx.float32, batch = 1)
        sliding_f32.rel_proj[1, 0] = mx.array(-1e22, mx.float32)
        check(sliding_f32, False, size = 8, dtype = mx.float32, batch = 1)
        sliding_f32.rel_proj[1, 0] = mx.array(-0.25, mx.float32)
        check(sliding_f32, True, size = 8, dtype = mx.float32, batch = 1)
        f32_buf = np.frombuffer(memoryview(sliding_f32.rel_proj), np.float32)
        f32_buf[1 * 8] = -math.inf
        check(sliding_f32, False, size = 8, dtype = mx.float32, batch = 1)
        f32_buf[1 * 8] = -0.25
        check(sliding_f32, True, size = 8, dtype = mx.float32, batch = 1)
        host_checks.clear()
        x, cache = call_inputs(size = 1, dtype = mx.float32)
        case.guards.clear()
        case.delegates.clear()
        mx.eval(mx.compile(lambda t: sliding_f32(t, cache = cache))(x))
        assert case.guards and not case.delegates and not host_checks
        check(sliding_plain, False, size = 8, dtype = mx.float32, batch = 1)
        assert not host_checks
        x_q, _ = call_inputs(size = 8, batch = 1)
        expected_q = case.stock(sliding_loop, x_q, (QuantizedKVCache(group_size = 64, bits = 8), None))
        case.delegates.clear()
        actual_q = sliding_loop(x_q, cache = (QuantizedKVCache(group_size = 64, bits = 8), None))
        assert not case.delegates and not host_checks
        assert mx.array_equal(actual_q.view(mx.uint8), expected_q.view(mx.uint8)).item()
        with monkeypatch.context() as patch:
            for bad in (
                mx.array([-math.inf, math.inf, math.nan, 1e38] * 8, mx.bfloat16).reshape(1, 1, 32),
                mx.array([-math.inf, math.inf, 1.0, -1.0] * 8, mx.bfloat16).reshape(1, 1, 32),
                mx.full((1, 1, 32), 1e20, mx.bfloat16),
            ):
                patch.setitem(sliding_loop, "r_proj", lambda x, v = bad: v)
                check(sliding_loop, True, size = 8, batch = 1)
                patch.setitem(sliding_plain, "r_proj", lambda x, v = bad: v)
                check(sliding_plain, True, size = 8, batch = 1)
        sliding_loop.rel_proj[1, 0] = -mx.inf
        check(sliding_loop, False, size = 8, batch = 1)
        sliding_loop.rel_proj[1, 0] = mx.array(1e37, mx.bfloat16)
        check(sliding_loop, False, size = 8, batch = 1)
        sliding_loop.rel_proj[1, 0] = mx.array(0.25, mx.bfloat16)
        check(sliding_loop, True, size = 8, batch = 1)
        check(sliding_plain, False, size = 8, dtype = mx.float16, batch = 2, padding = (8, 0))
        for bad_thresh in (-1.0, 0.0, float.fromhex("0x0.0000000000008p-1022"), math.inf):
            with monkeypatch.context() as patch:
                patch.setattr(sliding_plain.config, "rel_l2_clip_threshold", bad_thresh)
                check(sliding_plain, False, size = 8, batch = 1)
        with monkeypatch.context() as patch:
            big_cfg = language.TextConfig.from_dict({**vars(sliding_d32.config), "rel_l2_clip_threshold": 1e20})
            small_cfg = language.TextConfig.from_dict({**vars(sliding_d32.config), "rel_l2_clip_threshold": 8.0})
            patch.setitem(sliding_d32, "rel_proj", mx.full((16, 8), -1e22, mx.bfloat16))
            mx.eval(sliding_d32.rel_proj)
            big_r = mx.full((1, 1, 32), 1e18, mx.bfloat16)

            def swap_cfg(x):
                sliding_d32.config = small_cfg
                return big_r

            patch.setattr(sliding_d32, "config", big_cfg)
            patch.setitem(sliding_d32, "r_proj", swap_cfg)
            assert (check(sliding_d32, False, setup = lambda: setattr(sliding_d32, "config", big_cfg),
                          size = 8, batch = 1) == 0).all().item()

            def mutate_thresh(x):
                sliding_d32.config.rel_l2_clip_threshold = 1e20
                return big_r

            mut_cfg = language.TextConfig.from_dict({**vars(sliding_d32.config), "rel_l2_clip_threshold": 8.0})
            patch.setattr(sliding_d32, "config", mut_cfg)
            patch.setitem(sliding_d32, "r_proj", mutate_thresh)
            assert (check(sliding_d32, False, setup = lambda: setattr(mut_cfg, "rel_l2_clip_threshold", 8.0),
                          size = 8, batch = 1) == 0).all().item()

            patch.setitem(sliding_d32, "rel_proj", mx.full((16, 8), 0.25, mx.bfloat16))
            mx.eval(sliding_d32.rel_proj)
            same_a = language.TextConfig.from_dict({**vars(sliding_d32.config), "rel_l2_clip_threshold": 8.0})
            same_b = language.TextConfig.from_dict({**vars(sliding_d32.config), "rel_l2_clip_threshold": 8.0})

            def swap_same_thresh(x):
                sliding_d32.config = same_b
                return mx.ones((1, 1, 32), mx.bfloat16)

            patch.setattr(sliding_d32, "config", same_a)
            patch.setitem(sliding_d32, "r_proj", swap_same_thresh)
            check(sliding_d32, False, setup = lambda: setattr(sliding_d32, "config", same_a), size = 8, batch = 1)

        def evil_prepare(x, k, v):
            q, k_, v_, r = language.Attention._prepare_heads(sliding_d32, x, k, v)
            r[...] = -mx.inf
            return q, k_, v_, r

        sliding_d32._prepare_heads = evil_prepare
        try:
            assert (check(sliding_d32, False, size = 8, batch = 1) == 0).all().item()
        finally:
            delattr(sliding_d32, "_prepare_heads")

        def evil_attn(q, k, v, r, sinks, kv):
            r[...] = -mx.inf
            return language.Attention._attention(sliding_d32, q, k, v, r, sinks, kv)

        sliding_d32._attention = evil_attn
        try:
            assert (check(sliding_d32, False, size = 8, batch = 1) == 0).all().item()
        finally:
            delattr(sliding_d32, "_attention")

        sliding_plain._prepare_heads = lambda x, k, v: (
            x.reshape(1, 1, 2, 128), k.reshape(1, 1, 1, 128), v.reshape(1, 1, 1, 128),
            mx.full((1, 1, 2, 16), -mx.inf, x.dtype),
        )
        try:
            assert (check(sliding_plain, False, size = 8, batch = 1) == 0).all().item()
        finally:
            delattr(sliding_plain, "_prepare_heads")
        check(sliding_plain, True, size = 8, batch = 1)
        with monkeypatch.context() as patch:
            orig_l2 = language.l2_clip
            patch.setattr(language, "l2_clip", lambda *a, **kw: orig_l2(*a, **kw))
            check(sliding_plain, False, size = 8, batch = 1)
        with monkeypatch.context() as patch:
            kernels_mod = sys.modules["mlx_vlm.models.inkling2.kernels"]
            orig_pah = kernels_mod.prepare_attention_heads
            patch.setattr(kernels_mod, "prepare_attention_heads", lambda *a, **kw: orig_pah(*a, **kw))
            check(sliding_loop, False, size = 8, batch = 1)
        check(global_scaled, False, size = 8, batch = 1)
        x, (cache, _) = call_inputs(size = 8, batch = 1)
        q, k, v, r = sliding_plain._prepare_heads(x, x[..., :128], x[..., :128])
        r[...] = -mx.inf
        q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
        k, v = cache.update_and_fetch(k, v)
        sinks = mx.full((1, 2, 1, 1), -mx.inf, mx.bfloat16)
        case.guards.clear()
        case.delegates.clear()
        out = sliding_plain._attention(q, k, v, r, sinks, cache)
        assert case.guards and not case.delegates and (out == 0).all().item()
        sliding_loop.train()
        check(sliding_loop, False, size = 8, batch = 1)
        sliding_loop.eval()
        training[0] = True
        check(sliding_loop, False, size = 8, batch = 1)
        training[0] = False
    assert vars(language.Attention)["__call__"] is orig_call
    assert vars(language.Attention)["_prepare_heads"] is orig_prepare
    assert vars(language.Attention)["_attention"] is case.original


def _relative_operands(tokens, history, sliding, extent, *, dtype = mx.bfloat16, heads = 4, kv_heads = 2, head_dim = 128,
                       d_rel = 16, padding = None, sink = None, strided = False, cast = {}, seed = 0):
    keys = mx.random.split(mx.random.key(seed), 6)
    size, batch = history + tokens, 1 if padding is None else len(padding)
    # A strided operand has the same values behind a non-unit innermost stride.
    layout = (lambda a: mx.contiguous(a.swapaxes(-1, -2)).swapaxes(-1, -2)) if strided else (lambda a: a)
    q = mx.random.normal((batch, tokens, heads, head_dim), key = keys[0]).astype(dtype).transpose(0, 2, 1, 3)
    k, v = (mx.concatenate([mx.random.normal((batch, kv_heads, size, head_dim), key = key).astype(dtype),
                            mx.zeros((batch, kv_heads, 1, head_dim), dtype)], axis = 2) for key in keys[1:3])
    rel = (0.3 * mx.random.normal((batch, tokens, heads, d_rel), key = keys[3])).astype(dtype)
    proj = (0.3 * mx.random.normal((d_rel, extent), key = keys[4])).astype(dtype)
    sinks = mx.random.normal((batch, heads, tokens, 1), key = keys[5]).astype(dtype)
    if sink is not None:
        sinks = mx.full(sinks.shape, sink, dtype)
    if padding is not None:
        padding = mx.array([p for p in padding for _ in range(1 + strided)], cast.get("padding", mx.int32))[::1 + strided]
    operands = dict(q = layout(q), k = layout(k), v = layout(v), rel = layout(rel), proj = proj, sinks = layout(sinks))
    operands.update({name: operands[name].astype(to) for name, to in cast.items() if name != "padding"})
    return (*operands.values(), sliding, extent, padding)


def _relative_stock(q, k, v, rel, proj, sinks, sliding, extent, padding, offset = None):
    from mlx_vlm.models.inkling import language

    size, tokens = k.shape[2] - 1, q.shape[2]
    offset = size - tokens if offset is None else offset
    mask = language.banded_additive_mask(rel, proj, offset, size, sliding, extent, left_padding = padding,
                                         shape_ref = k[:, :, :size])
    mask = mx.concatenate([mask, sinks], axis = -1)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale = q.shape[-1] ** -0.5, mask = mask)


def _relative_reference(sliding, extent):
    return lambda q, k, v, rel, proj, sinks, offset, padding: _relative_stock(q, k, v, rel, proj, sinks, sliding,
                                                                              extent, padding, offset = offset)


_SWEEP_GEOMETRIES = {
    "a": (128, 64, 64, 48, {}), "b": (130, 70, 0, 40, {}), "c": (64, 0, 0, 16, {}), "d": (192, 128, 32, 24, {}),
    "e": (150, 90, 64, 48, {"strided": True, "padding": (0, 70, 5)}), "f": (77, 50, 32, 24, {"before": 30}),
    "g": (200, 100, 0, 48, {"padding": (150, 3)}), "h": (300, 1023, 1024, 1024, {"before": 500}),
}
# Builds that compiled wrong on an M5 (NAX) under mlx 0.32.5 and 0.33.0, by (head_dim, d_rel).
_NAX_WRONG_BUILDS = {(64, 16): "abdf", (64, 24): "acdef", (64, 31): "abcdefgh", (64, 32): "acdefg", (96, 24): "efh",
                     (96, 31): "abcdefg", (96, 32): "bcefgh", (128, 31): "f", (128, 32): "bf"}


def test_relative_probe_refuses_exactly_the_builds_that_differ_from_stock(monkeypatch):
    pytest.importorskip("mlx_vlm.models.inkling.language")
    from unsloth_zoo.mlx import attention

    inkling = [(128, 16, geometry, True)
               for geometry in ((130, 70, 512, 512, {}), (150, 90, 0, 1024, {}), (150, 90, 0, 1024, {"padding": (3, 0)}))]
    builds = [(D, d_rel, _SWEEP_GEOMETRIES[g], False) for (D, d_rel), gs in _NAX_WRONG_BUILDS.items() for g in gs]
    misjudged, launch = [], attention.relative_attention

    def probe(route, batch, proj, sliding, extent):
        seen, reference = [], _relative_reference(sliding, extent)
        accepted = attention.relative_attention_probe(route, batch, proj, route.head_dim ** -0.5,
                                                      lambda *args: seen.append(args) or reference(*args))
        q, k, v, rel, proj, sinks = seen[0][:6]
        mask = q.nbytes // q.shape[3] * k.shape[2]
        assert attention.relative_attention_probe_bytes(route, batch) == (
            3 * q.nbytes + k.nbytes + v.nbytes + rel.nbytes + proj.nbytes + sinks.nbytes + 2 * mask)
        return accepted

    for D, d_rel, (tokens, history, sliding, extent, options), own in builds + inkling:
        options = dict(options)
        before = options.pop("before", 0)
        route, exact = None, []
        for more, extra in ((0, 0), (64, 32)):
            operands = _relative_operands(tokens + more, history + extra, sliding, extent, head_dim = D, d_rel = d_rel,
                                          **options)
            q, k, v, rel, proj, sinks, _, _, padding = operands
            call = attention.relative_attention_route(q, k, v, rel, proj, sinks, sliding, extent, padding)
            assert route in (None, call)
            route = call
            offset = k.shape[2] - 1 - tokens - more - before
            actual = attention.relative_attention(route, q, k, v, rel, proj, sinks, padding, D ** -0.5, offset)
            expected = _relative_stock(*operands, offset = offset)
            exact.append(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
        accepted = probe(route, q.shape[0], proj, sliding, extent)
        if accepted != all(exact) or not (accepted or (route.family == "nax" and not own)):
            misjudged.append((route, accepted, exact))
    assert not misjudged
    monkeypatch.setattr(attention, "relative_attention", lambda *args: launch(*args).at[-1, 2, -2, 0].add(1))
    for D, d_rel, (tokens, history, sliding, extent, options), _ in inkling:
        q, k, v, rel, proj, sinks, _, _, padding = _relative_operands(tokens, history, sliding, extent, **options)
        route = attention.relative_attention_route(q, k, v, rel, proj, sinks, sliding, extent, padding)
        assert probe(route, q.shape[0], proj, sliding, extent) is False


def test_relative_probe_reaches_every_key_block_and_tail():
    from unsloth_zoo.mlx import attention

    for (bq, bk), extent, sliding, align_q, align_k, padded, batch in itertools.product(
            ((64, 32), (32, 32), (32, 16)), (16, 48, 1024), (0, 64, 1024), (False, True), (False, True), (False, True),
            (1, 3, 8)):
        route = attention.RelativeRoute("nax", mx.bfloat16, bq, bk, 128, 16, extent, sliding, align_q, align_k, padded, ())
        B, heads, kv_heads, rows, keys, offset, padding = attention._relative_probe_geometry(route, batch)
        band = max(extent, sliding)
        assert heads % kv_heads == 0 and heads > kv_heads > 1
        assert rows >= 2 * bq and offset - band + 1 >= bk
        assert -(-(offset + bq) // bk) * bk + bk <= keys - 1
        assert offset + rows - 1 >= (keys - 1) // bk * bk
        assert (rows % bq == 0) == align_q and (keys % bk == 0) == align_k
        assert align_q or rows % bq % 16 > 8
        assert align_k or keys % bk > 1
        assert B > 1
        if padded:
            assert len(padding) == B and (B < 8) == (batch < 8)
            assert any(p % bk and p < offset - band for p in padding) and any(offset < p < offset + rows for p in padding)
        else:
            assert padding == ()


@pytest.mark.parametrize("tokens,history,sliding,extent,options", [
    (9, 30, 16, 12, {}), (77, 50, 32, 24, {}), (128, 64, 64, 48, {}), (128, 63, 64, 48, {}), (300, 1023, 1024, 1024, {}),
    (200, 100, 0, 48, {"padding": (150, 3), "sink": math.nan}), (200, 100, 64, 48, {"padding": (37, 0), "sink": -math.inf}),
    (64, 40, 16, 12, {"padding": (60, 0), "sink": -math.inf}), (130, 70, 0, 40, {"head_dim": 64, "d_rel": 32}),
    (130, 70, 50, 40, {"head_dim": 96, "d_rel": 5}), (150, 90, 64, 48, {"strided": True, "padding": (0, 70, 5)}),
    (150, 90, 64, 48, {"strided": True, "head_dim": 64}), (77, 50, 32, 24, {"before": 30}), (128, 64, 64, 48, {"before": 32}),
    (130, 70, 50, 40, {"head_dim": 96, "d_rel": 5, "before": 9}), (200, 100, 0, 48, {"padding": (150, 3), "before": 64}),
    (150, 90, 64, 48, {"strided": True, "head_dim": 64, "before": 20}), (300, 1023, 1024, 1024, {"before": 500}),
    (130, 70, 512, 512, {}), (150, 90, 0, 1024, {}),
    (2048, 0, 1024, 1024, {"required": True}), (2048, 0, 0, 1024, {"required": True}),
    (72, 2902, 1024, 1024, {"required": True}), (1879, 1095, 1024, 1024, {"before": 72, "required": True}),
    (1398, 2601, 0, 1024, {"before": 553, "required": True}), (553, 3446, 0, 1024, {"required": True}),
    (64, 40, 16, 12, {"before": -40, "sink": -math.inf}),
])
def test_relative_attention_matches_the_stock_mask_and_sdpa(tokens, history, sliding, extent, options):
    pytest.importorskip("mlx_vlm.models.inkling.language")
    from unsloth_zoo.mlx import attention

    options = dict(options)
    before = options.pop("before", 0)   # a query tile ending this many rows before the last query
    required = options.pop("required", False)
    route = None
    for more, extra, earlier in ((0, 0, 0), (64, 32, 0), (0, 0, 7)):
        if earlier > history - before:
            continue
        operands = _relative_operands(tokens + more, history + extra, sliding, extent, **options)
        q, k, v, rel, proj, sinks, _, _, padding = operands
        offset = k.shape[2] - 1 - tokens - more - before - earlier
        call = attention.relative_attention_route(q, k, v, rel, proj, sinks, sliding, extent, padding)
        if route is None:
            route = call
            assert attention._relative_kernel(route.family) is not None, (
                f"the installed mlx {route.family} attention headers no longer match their pin in _RELATIVE_FAMILIES")
            if not attention.relative_attention_probe(route, q.shape[0], proj, q.shape[-1] ** -0.5,
                                                      _relative_reference(sliding, extent)):
                assert not required, route
                assert route.family == "nax"
                return
        assert call == route
        actual = attention.relative_attention(route, q, k, v, rel, proj, sinks, padding, q.shape[-1] ** -0.5, offset)
        expected = _relative_stock(*operands, offset = offset)
        mx.eval(actual, expected)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()


def test_relative_attention_skips_masked_blocks_on_both_sides():
    q, k, v, rel, proj, sinks, sliding, extent, pad = _relative_operands(64, 192, 64, 64)
    route = attention.relative_attention_route(q, k, v, rel, proj, sinks, sliding, extent, pad)

    def attend(values):
        return attention.relative_attention(route, q, k, values, rel, proj, sinks, pad, q.shape[-1] ** -0.5, 128)

    expected = attend(v)
    col = mx.arange(v.shape[2])[:, None]
    poisoned = mx.where((col < 32) | (col == 224), mx.array(math.nan, v.dtype), v)
    actual = attend(poisoned)
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()


@pytest.mark.parametrize("tokens,options", [
    (1, {}), (4, {}), (8, {}), (40, {"dtype": mx.float16}), (40, {"dtype": mx.float32}), (40, {"head_dim": 32}), (40, {"d_rel": 33}),
    (40, {"cast": {"sinks": mx.float32}}), (40, {"cast": {"proj": mx.float16}}),
    (40, {"padding": (0,), "cast": {"padding": mx.int64}}), (40, {"kv_heads": 3}), (40, {"value_dim": 64}),
])
def test_relative_attention_refuses_unsupported_calls(tokens, options):
    from unsloth_zoo.mlx import attention

    options = dict(options)
    value_dim = options.pop("value_dim", None)
    q, k, v, rel, proj, sinks, sliding, extent, padding = _relative_operands(tokens, 20, 16, 12, **options)
    v = v[..., :value_dim]
    assert attention.relative_attention_route(q, k, v, rel, proj, sinks, sliding, extent, padding) is None


@pytest.mark.parametrize("banded_case", [128], indirect = True)
@pytest.mark.parametrize("order", ["guard-only", "guard-first", "fused-first"])
def test_relative_inference_replaces_the_mask_after_a_bitwise_probe(banded_case, monkeypatch, tmp_path, order):
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRALinear

    case = banded_case
    layer, inference, attention = case.layer, case.inference, case.attention
    monkeypatch.delenv("UNSLOTH_MLX_INKLING2_ATTN")
    case.install(order)
    heads = layer._prepare_heads

    def relative_heads(x, k, v):
        q, k, v, rel = heads(x, k, v)
        return q, k, v, (0.3 * mx.random.normal(rel.shape, key = mx.random.key(rel.shape[1]))).astype(rel.dtype)

    layer._prepare_heads = relative_heads
    layer.sink_proj = sink = lambda x: mx.random.normal((*x.shape[:2], 2), key = mx.random.key(5)).astype(x.dtype)
    fused, launch = [], attention.relative_attention
    monkeypatch.setattr(attention, "relative_attention", lambda *args: fused.append(1) or launch(*args))

    def run(delegated, launched, **geometry):
        x, cache = case.inputs(**geometry)
        expected = case.stock(layer, x, cache)
        case.delegates.clear()
        fused.clear()
        actual = layer(x, cache = cache)
        assert (len(case.delegates), len(fused)) == (delegated, launched)
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()
        return x, actual

    layer.sliding = 4
    with inference.proven_banded_attention(layer):
        with monkeypatch.context() as patch:
            seen, route = [], attention.relative_attention_route
            patch.setattr(attention, "relative_attention_route", lambda *args: seen.append(args) or route(*args))
            patch.setattr(inference, "_RELATIVE_PROBE_BYTES", 0)
            run(1, 0, tokens = 40, size = 70)
            assert list(inference._RELATIVE_VERDICTS.values()) == [False]
            inference._RELATIVE_VERDICTS.clear()
            q, k, v, rel, proj, sinks, _, _, padding = seen[-1]
            probe = attention.relative_attention_probe_bytes(route(*seen[-1]), q.shape[0])
            fits = q.nbytes + sum(a.nbytes for a in (q, k, v, rel, proj, sinks, padding)) + inference._RELATIVE_PROBE_TILE + probe
            for budget in (probe, fits - 1):
                patch.setattr(inference, "_RELATIVE_PROBE_BYTES", budget)
                run(1, 0, tokens = 40, size = 70)
                assert not inference._RELATIVE_VERDICTS
            patch.setattr(inference, "_RELATIVE_PROBE_BYTES", fits)
            run(2, 2, tokens = 40, size = 70)
            patch.setattr(case.language, "_ATTENTION_TILE_BYTES", 20 * 2 * 2 * 71 * 2)
            geometry = dict(tokens = 40, size = 70, batch = 2, padding = (32, 0))
            attend = inference._relative_attend
            with monkeypatch.context() as split:
                split.setattr(inference, "_relative_attend", lambda *args, split_step = None:
                              None if split_step is not None else attend(*args))
                _, tiled = run(0, 2, **geometry)
            _, whole = run(0, 1, **geometry)
            assert mx.array_equal(whole.view(mx.uint8), tiled.view(mx.uint8)).item()
        _, before = run(0, 1, tokens = 40, size = 70)
        layer.rel_proj[:, 3] = layer.rel_proj[:, 3] + 4
        _, after = run(0, 1, tokens = 40, size = 70)
        assert not mx.array_equal(before.view(mx.uint8), after.view(mx.uint8)).item()
        run(2, 2, tokens = 40, size = 70, padding = None)
        base = nn.Linear(case.inputs()[0].shape[-1], 2)
        base.set_dtype(mx.bfloat16)
        layer.sink_proj = base.train()  # an unadapted submodule that is training
        run(1, 0, tokens = 40, size = 70)
        lora = LoRALinear.from_base(base, r = 4)
        lora.lora_b = mx.ones_like(lora.lora_b)
        layer.sink_proj = lora.eval()
        run(1, 0, tokens = 40, size = 70)
        layer.sink_proj = sink
        layer.sliding = 0
        run(2, 2, tokens = 33, size = 60)
        run(0, 1, tokens = 33, size = 60)
        with monkeypatch.context() as patch:
            patch.setattr(layer, "modules", None)  # a refused call does not walk the layer
            run(1, 0, tokens = 8, size = 60)
        with monkeypatch.context() as patch:
            patch.setenv("UNSLOTH_MLX_INKLING2_ATTN", "0")
            run(1, 0, tokens = 33, size = 60, batch = 8, padding = (1, 0) * 4)  # stock's libraries; device padding
        with mx.config.scoped_update(MLX_METAL_RUNTIME_COMPILE = 0):  # needs the fused library for it still unbuilt
            run(2, 2, tokens = 33, size = 60, batch = 8, padding = (1, 0) * 4)
            run(1, 0, tokens = 33, size = 60, batch = 8, padding = (1, 0) * 4)
        with monkeypatch.context() as patch:
            trace = inference._SCOPED_MOE_TRACE.set(True)
            try:
                patch.setattr(inference, "_RELATIVE_VERDICTS", {})
                run(1, 0, tokens = 33, size = 60)
            finally:
                inference._SCOPED_MOE_TRACE.reset(trace)
        with mx.config.scoped_update(MLX_SDPA_VJP_FALLBACK = 1):
            run(1, 0, tokens = 33, size = 60)
        x, _ = run(0, 1, tokens = 33, size = 60)
        _, cache = case.inputs(tokens = 33, size = 60)
        fused.clear()
        compiled = mx.compile(lambda a: layer(a, cache = cache))(x)
        assert not fused, "a warm call compiled with traced inputs keeps the native path"
        assert mx.array_equal(compiled.view(mx.uint8), case.stock(layer, x, cache).view(mx.uint8)).item()

        def native(transform):
            got = transform()
            with monkeypatch.context() as patch:
                patch.setenv("UNSLOTH_MLX_INKLING2_ATTN", "0")
                assert all(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item() for a, b in zip(got, transform()))

        def through(s):  # sink logits reach the native mask only through its concatenation
            with monkeypatch.context() as patch:
                patch.setattr(layer, "sink_proj", lambda _: s)
                return layer(x, cache = cache)

        # Every transform takes the native path, first on an empty verdict table, then on the warm one.
        s, warm, saved = sink(x), inference._RELATIVE_VERDICTS, str(tmp_path / "through.mlxfn")
        for verdicts in ({}, warm):
            monkeypatch.setattr(inference, "_RELATIVE_VERDICTS", verdicts)
            fused.clear()
            known = dict(verdicts)
            # The second call's operands are not traced; only mlx's own grad-tracing state marks it.
            native(lambda: [mx.grad(lambda s: (through(s) * through(sink(x))).astype(mx.float32).sum())(s)])
            native(lambda: mx.jvp(through, [s], [mx.ones_like(s)])[1])
            native(lambda: [mx.vmap(through)(mx.stack([s, 2 * s]))])
            native(lambda: (mx.export_function(saved, through, s), mx.import_function(saved)(s))[1])
            assert not fused and verdicts == known
        # A warm call allocates less than one copy of the sink-extended mask it no longer builds.
        tokens, size = 2048, 2100
        run(2, 2, tokens = tokens, size = size)
        x, cache = case.inputs(tokens = tokens, size = size)
        mx.eval(x)
        mx.synchronize()
        mx.reset_peak_memory()
        active = mx.get_active_memory()
        mx.eval(layer(x, cache = cache))
        assert mx.get_peak_memory() - active < x.shape[0] * layer.n_heads * tokens * (size + 1) * x.dtype.size
        layer.train()
        run(0, 0, tokens = 33, size = 60)
        layer.eval()
    run(0, 0, tokens = 33, size = 60)


@pytest.mark.parametrize("banded_case", [128], indirect = True)
def test_verified_relative_attention_skips_the_split_and_bounds_fallback(banded_case, monkeypatch):
    case = banded_case
    layer, inference, attention = case.layer, case.inference, case.attention
    monkeypatch.delenv("UNSLOTH_MLX_INKLING2_ATTN")
    case.install()
    tokens, step = 144, 73
    q, k, v, rel, proj, sinks, _, _, _ = _relative_operands(tokens, 30, 4, 8, heads = 2, kv_heads = 1, d_rel = 4)
    mask_row_bytes = q.shape[1] * k.shape[2] * q.itemsize
    layer.sliding, layer.rel_proj = 4, proj
    args = (q, k[:, :, :-1], v[:, :, :-1], rel, sinks, None)
    mx.eval(args)
    launch, evaluate, attend = attention.relative_attention, mx.eval, inference._relative_attend
    rows, evals = [], []

    def counted(route, queries, *args):
        rows.append(queries.shape[2])
        return launch(route, queries, *args)

    def run(expected_rows, expected_evals):
        rows.clear()
        evals.clear()
        out = layer._attention(*args)
        assert rows == expected_rows and len(evals) == expected_evals
        return out.view(mx.uint16)

    with inference.proven_banded_attention(layer):
        expected = layer._attention(*args)
        mx.eval(expected)
        if not any(inference._RELATIVE_VERDICTS.values()):
            pytest.skip("the installed relative kernel failed its first-use probe")
        monkeypatch.setattr(attention, "relative_attention", counted)
        monkeypatch.setattr(mx, "eval", lambda *args: evals.append(1) or evaluate(*args))
        monkeypatch.setattr(case.language, "_ATTENTION_TILE_BYTES", step * mask_row_bytes)
        actual = run([tokens], 0)
        with monkeypatch.context() as split:
            split.setattr(inference, "_relative_attend", lambda *args, split_step = None:
                          None if split_step is not None else attend(*args))
            before = run([step, tokens - step], 3)
        assert mx.array_equal(actual, before).item()
        assert mx.array_equal(actual, expected.view(mx.uint16)).item()
        with monkeypatch.context() as refusal:
            refusal.setattr(attention, "relative_attention", lambda route, q, *args:
                            (rows.append(tokens) or None) if q.shape[2] == tokens else counted(route, q, *args))
            assert mx.array_equal(run([tokens, step, tokens - step], 3), before).item()
        rows.clear()
        with pytest.raises(ValueError, match = "transformation"):
            mx.compile(lambda relative: layer._attention(*args[:3], relative, sinks, None))(rel)
        assert not rows

        route = attention.relative_attention_route(q, k, v, rel, proj, sinks, 4, layer.rel_extent, None)
        dispatch = attention._unmasked_rows_dispatch(mx.fast.scaled_dot_product_attention)
        prefix = tokens - route.block_q
        monkeypatch.setattr(case.language, "_ATTENTION_TILE_BYTES", prefix * mask_row_bytes)
        monkeypatch.setitem(inference._RELATIVE_VERDICTS, (route._replace(align_q = True), dispatch), False)
        run([prefix], 3)

        monkeypatch.setattr(case.language, "_ATTENTION_TILE_BYTES", (tokens - 6) * mask_row_bytes)
        run([tokens - 6], 3)


@pytest.mark.parametrize("banded_case", [128], indirect = True)
@pytest.mark.parametrize("failure", [None, "class", "sample", "budget"])
def test_relative_attention_probes_an_unseen_whole_query_class(banded_case, monkeypatch, failure):
    case = banded_case
    layer, inference, attention = case.layer, case.inference, case.attention
    monkeypatch.delenv("UNSLOTH_MLX_INKLING2_ATTN")
    case.install()
    q, k, v, rel, proj, sinks, _, _, _ = _relative_operands(128, 30, 4, 8, heads = 2, kv_heads = 1, d_rel = 4)
    layer.sliding, layer.rel_proj = 4, proj
    args = (q, k[:, :, :-1], v[:, :, :-1], rel, sinks, None)
    route = attention.relative_attention_route(q, k, v, rel, proj, sinks, 4, layer.rel_extent, None)
    step = route.block_q - 5 if failure == "budget" else 65
    monkeypatch.setattr(case.language, "_ATTENTION_TILE_BYTES", step * 2 * k.shape[2] * q.itemsize)
    original = type(layer)._attention
    launch, probe = attention.relative_attention, attention.relative_attention_probe
    reference = inference._relative_reference
    launches, probes, references = [], [], []

    def counted(route, query, *operands):
        launches.append(query.shape[2])
        out = launch(route, query, *operands)
        if failure == "sample" and route.align_q and query.shape[2] < q.shape[2]:
            return out.at[0, -1, -1].add(1)
        return out

    def checked(route, *args):
        probes.append(route)
        if failure == "class":
            return False
        with monkeypatch.context() as own:
            own.setattr(attention, "relative_attention", launch)
            return probe(route, *args)

    def recorded(*args):
        native = reference(*args)

        def run(query, keys, *operands):
            references.append((query.shape[2], keys.shape[2]))
            return native(query, keys, *operands)

        return run

    attend = inference._relative_attend
    with inference.proven_banded_attention(layer):
        with monkeypatch.context() as split:
            split.setattr(inference, "_relative_attend", lambda *args, split_step = None:
                          None if split_step is not None else attend(*args))
            expected = layer._attention(*args)
            mx.eval(expected)
        dispatch = attention._unmasked_rows_dispatch(mx.fast.scaled_dot_product_attention)
        if not inference._RELATIVE_VERDICTS.get((route._replace(align_q = False), dispatch)):
            pytest.skip("the installed split kernel failed its first-use probe")
        assert (route, dispatch) not in inference._RELATIVE_VERDICTS
        monkeypatch.setattr(attention, "relative_attention", counted)
        monkeypatch.setattr(attention, "relative_attention_probe", checked)
        monkeypatch.setattr(inference, "_relative_reference", recorded)
        if failure == "budget":
            tiles, tail = divmod(q.shape[2], step)
            assert route.align_q and attention._RELATIVE_MIN_ROWS <= tail < step < route.block_q
            expected = original(layer, *args)
            actual = layer._attention(*args)
            assert launches == [step] * tiles + [tail]
            assert not probes and (route, dispatch) not in inference._RELATIVE_VERDICTS
            assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
            return
        for _ in range(2):
            launches.clear()
            actual = layer._attention(*args)
            assert (128 in launches) == (failure is None)
            assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
        assert probes == [route]
        assert (128, k.shape[2]) not in references
        assert inference._RELATIVE_VERDICTS[route, dispatch] is (failure is None)


@pytest.mark.parametrize("banded_case", [128], indirect = True)
@pytest.mark.parametrize("concurrent", [False, True])
def test_relative_inference_keeps_stock_after_a_mismatch(banded_case, monkeypatch, concurrent):
    case = banded_case
    layer, inference, attention = case.layer, case.inference, case.attention
    monkeypatch.delenv("UNSLOTH_MLX_INKLING2_ATTN")
    case.install()
    launch, wrong, settled = attention.relative_attention, [not concurrent], inference._settled
    # Only the last request's last row differs, and every row is compared as its own tile.
    def mismatch(route, q, *args):
        out = launch(route, q, *args)
        return out.at[-1, :, -1].add(1) if wrong[0] and q.shape[2] == 40 else out

    monkeypatch.setattr(attention, "relative_attention", mismatch)
    monkeypatch.setattr(inference, "_RELATIVE_PROBE_TILE", 2 * 128)

    def interleaved(verdict):
        # Another first use of the class finishes its check, on a mismatch, while this one waits in `.item()`.
        if not wrong[0]:
            wrong[0] = True
            x, cache = case.inputs(tokens = 40, size = 70)
            layer(x, cache = cache)
        return settled(verdict)

    monkeypatch.setattr(inference, "_settled", interleaved)
    with inference.proven_banded_attention(layer):
        for checks in (2 * (1 + concurrent), 1):
            x, cache = case.inputs(tokens = 40, size = 70)
            case.delegates.clear()
            actual = layer(x, cache = cache)
            assert len(case.delegates) == checks
            assert mx.array_equal(actual.view(mx.uint8), case.stock(layer, x, cache).view(mx.uint8)).item()
    assert list(inference._RELATIVE_VERDICTS.values()) == [False]


@pytest.mark.parametrize("banded_case", [128], indirect = True)
def test_relative_inference_keeps_stock_when_its_class_probe_differs(banded_case, monkeypatch):
    case = banded_case
    layer, inference, attention = case.layer, case.inference, case.attention
    monkeypatch.delenv("UNSLOTH_MLX_INKLING2_ATTN")
    case.install()
    launch, lengths = attention.relative_attention, []

    def wrong_on_long_inputs(route, q, k, *args):
        lengths.append(k.shape[2])
        out = launch(route, q, k, *args)
        return out if k.shape[2] == 71 else out.at[-1, 0, -1, 0].add(1)

    monkeypatch.setattr(attention, "relative_attention", wrong_on_long_inputs)
    with inference.proven_banded_attention(layer):
        for size in (70, 134):
            x, cache = case.inputs(tokens = 40, size = size)
            case.delegates.clear()
            actual = layer(x, cache = cache)
            assert mx.array_equal(actual.view(mx.uint8), case.stock(layer, x, cache).view(mx.uint8)).item()
    assert list(inference._RELATIVE_VERDICTS.values()) == [False]
    assert len(lengths) == 2 and lengths[0] == 71 and lengths[1] > 71


@pytest.mark.parametrize("banded_case", [128], indirect = True)
@pytest.mark.parametrize("change", ["pins", "headers", "compile"])
def test_relative_inference_stays_native_without_a_verdict(banded_case, monkeypatch, change):
    case = banded_case
    layer, inference, attention = case.layer, case.inference, case.attention
    monkeypatch.delenv("UNSLOTH_MLX_INKLING2_ATTN")
    case.install()
    families = {"pins": {"pin": "0" * 16}, "headers": {"reference": "steel/attn/kernels/missing.h"}}.get(change)
    if families:
        monkeypatch.setattr(attention, "_RELATIVE_FAMILIES",
                            {name: family._replace(**families) for name, family in attention._RELATIVE_FAMILIES.items()})
        attention._relative_kernel.cache_clear()
    try:
        with inference.proven_banded_attention(layer):
            for _ in range(2):
                x, cache = case.inputs(tokens = 40, size = 70)
                case.delegates.clear()
                call = lambda a: layer(a, cache = cache)
                actual = (mx.compile(call) if change == "compile" else call)(x)
                assert len(case.delegates) == 1
                assert mx.array_equal(actual.view(mx.uint8), case.stock(layer, x, cache).view(mx.uint8)).item()
        assert not inference._RELATIVE_VERDICTS
    finally:
        attention._relative_kernel.cache_clear()


def _sliding_mask(qL, kL, W):
    r, c = (mx.arange(qL) + (kL - qL))[:, None], mx.arange(kL)[None, :]
    return (c <= r) if W <= 0 else ((c <= r) & ((r - c) < W))


def _fp32_sliding_ref(q, k, v, scale, window_size=-1, sinks=None):
    with mx.stream(mx.cpu):
        B, H, qL, _ = q.shape
        gqa = H // k.shape[1]
        kf, vf = (mx.repeat(x.astype(mx.float32), gqa, axis=1) for x in (k, v))
        scores = mx.where(_sliding_mask(qL, k.shape[2], window_size),
                          (q.astype(mx.float32) @ kf.swapaxes(-1, -2)) * float(scale), -mx.inf)
        if sinks is not None:
            sink_col = mx.broadcast_to(sinks.astype(mx.float32)[None, :, None, None], (B, H, qL, 1))
            return mx.softmax(mx.concatenate([scores, sink_col], axis=-1), axis=-1)[..., :-1] @ vf
        return mx.softmax(scores, axis=-1) @ vf


def _assert_no_worse_than_stock(got, q, k, v, scale, window_size=-1, sinks=None, rows=()):
    mask = "causal" if window_size <= 0 else _sliding_mask(q.shape[2], k.shape[2], window_size)
    stock = attention._NATIVE_SDPA(q, k, v, scale=scale, mask=mask, **({"sinks": sinks} if sinks is not None else {}))
    ref = _fp32_sliding_ref(q, k, v, scale, window_size=window_size, sinks=sinks)
    mx.eval(got, stock, ref)
    ge, se = mx.abs(got.astype(mx.float32) - ref), mx.abs(stock.astype(mx.float32) - ref)
    slack = 1e-5
    assert float(ge.max().item()) <= float(se.max().item()) + slack, (q.dtype, q.shape, k.shape, window_size)
    for row in rows:
        assert float(ge[:, :, row].mean().item()) <= float(se[:, :, row].mean().item()) + slack, (q.dtype, row)


def _split_rn(shape, seed=0, dtype=mx.bfloat16):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


def _split_rot(cls, W, HKV, D, keep=0, wrap=False):
    c = cls(max_size=W, keep=keep)
    n = W if wrap else W + 8
    c.update_and_fetch(_split_rn((1, HKV, n, D), 1), _split_rn((1, HKV, n, D), 2))
    if wrap:
        for step in range(3):
            c.update_and_fetch(_split_rn((1, HKV, 1, D), 30 + step), _split_rn((1, HKV, 1, D), 40 + step))
        assert c._idx < c.offset
    return c


def _split_kv(cls, n, HKV, D):
    c = cls()
    c.update_and_fetch(_split_rn((1, HKV, n, D), 3), _split_rn((1, HKV, n, D), 4))
    return c


@pytest.fixture
def split_verify_env(monkeypatch):
    from types import SimpleNamespace
    from mlx_lm.models import cache as lm
    from mlx_vlm.models import cache as vlm
    from unsloth_zoo.mlx import attention, inference

    if not attention.split_verify_attention_available():
        pytest.skip("requires Metal split verify attention")
    for c in (lm, vlm):
        for cls in (c.KVCache, c.RotatingKVCache):
            monkeypatch.setattr(cls, "make_mask", cls.make_mask)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", attention._NATIVE_SDPA)
    attention.install_fused_attention()
    calls, split = [], attention.split_verify_attention

    def spy(q, k, v, sc, *, window_size=-1, sinks=None):
        calls.append((q.shape[2], k.shape[2], window_size))
        return split(q, k, v, sc, window_size=window_size, sinks=sinks)

    monkeypatch.setattr(attention, "split_verify_attention", spy)
    return SimpleNamespace(attention=attention, inference=inference, calls=calls)


@pytest.fixture
def split_verify_kernel():
    from unsloth_zoo.mlx import attention

    if not attention.split_verify_attention_available():
        pytest.skip("requires Metal split verify attention")
    return attention.split_verify_attention


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D,H,HKV", [(64, 16, 4), (128, 32, 2), (256, 16, 2)])
def test_split_verify_attention_matches_fp32_and_per_row_window(split_verify_kernel, dtype, D, H, HKV):
    if D == 128 and dtype == mx.bfloat16:
        from unittest.mock import patch

        from unsloth_zoo.mlx import attention
        with patch.object(attention, "split_verify_attention", wraps=split_verify_kernel) as fused:
            attention.probe_split_tree_attention()
            attention.probe_wide_split_tree_attention()
        assert [call.args[0].shape[2] for call in fused.call_args_list] == [8, 8, 16, 16]
        for wrong in (mx.bfloat16, mx.float16):
            off = lambda q, *args, **kwargs: split_verify_kernel(q, *args, **kwargs) + (q.dtype == wrong)
            with patch.object(attention, "split_verify_attention", off), pytest.raises(AssertionError):
                attention.probe_wide_split_tree_attention()
    split = split_verify_kernel
    scale = D ** -0.5
    cases = ((2, 65, 64, False, False), (4, 67, 64, True, True), (8, 71, 64, False, False),
             (12, 140, 64, False, True), (16, 144, 128, True, False),
             (12, 300, -1, False, False), (16, 305, -1, True, False), (4, 95, 61, False, False))
    for T, S, W, use_sinks, sentinels in cases:
        seed = D + T * 31 + S + int(use_sinks) * 7
        q = _split_rn((1, H, T, D), seed, dtype)
        k, v = _split_rn((1, HKV, S, D), seed + 1, dtype), _split_rn((1, HKV, S, D), seed + 2, dtype)
        if W > 0 and sentinels:
            v[:, :, : max(0, S - W - 1) + 1, :] = mx.array(40.0, dtype)
            v[:, :, -1:, :] = mx.array(-40.0, dtype)
        sinks = _split_rn((H,), seed + 3, dtype) if use_sinks else None
        got = split(q, k, v, scale, window_size=W, sinks=sinks)
        _assert_no_worse_than_stock(got, q, k, v, scale, window_size=W, sinks=sinks, rows=(0, T - 1))


@pytest.mark.skipif(not nax.nax_available(), reason="needs NAX")
@pytest.mark.parametrize("B,HKV,T,S", [(1, 2, 16, 2063), (2, 2, 16, 4301), (1, 8, 13, 2077), (2, 4, 9, 2049)])
def test_split_tree_nax_reads_every_masked_key(monkeypatch, B, HKV, T, S):
    from unittest.mock import Mock

    from unsloth_zoo.mlx import attention

    kernel = Mock(wraps=attention._split_tree_nax_kernel())
    monkeypatch.setattr(attention, "_split_tree_nax_kernel", lambda: kernel)
    monkeypatch.setitem(attention._SPLIT_TREE_PROBES, ":nax", True)
    monkeypatch.setattr(attention, "split_verify_attention", lambda *a, **k: pytest.fail("left the NAX kernel"))
    q, k, v = (_split_rn(shape, S + i, mx.bfloat16) for i, shape in enumerate(((B, 32, T, 128), (B, HKV, S + 40, 128), (B, HKV, S + 40, 128))))
    if B == 2:
        q = mx.stack([mx.zeros_like(q), q], axis=-1)[..., 1]
    else:
        q = mx.pad(q, [(0, 0)] * 3 + [(1, 0)])[..., 1:]
    k, v = k[:, :, :S], v[:, :, :S]
    mask = mx.random.uniform(shape=(B, T, S), key=mx.random.key(T)) < 0.5
    mask[:, 3], mask[:, 5] = False, mx.arange(S) >= S - 5
    got = attention.split_tree_attention(q, k, v, 128 ** -0.5, mask).astype(mx.float32)
    assert dict(kernel.call_args.kwargs["template"])["FULL_ROWS"] == (T == 16)
    with mx.stream(mx.cpu):
        want = attention._NATIVE_SDPA(*(x.astype(mx.float32) for x in (q, k, v)), scale=128 ** -0.5, mask=mask[:, None])
    kept = mx.array([i for i in range(T) if i != 3])
    assert mx.allclose(got[:, :, kept], want[:, :, kept], atol=0.002, rtol=0.012).item()
    assert mx.all(got[:, :, 3] == 0).item()


@pytest.mark.parametrize("cell, taken", [
    ({}, True), ({"T": 7}, False), ({"S": 2047}, False), ({"D": 64}, False), ({"dtype": mx.float16}, False),
    ({"probe": False}, False), ({"on": False}, False),
])
def test_split_tree_attention_takes_nax_only_where_it_was_faster(monkeypatch, cell, taken):
    from unsloth_zoo.mlx import attention

    c = {"T": 8, "S": 2048, "D": 128, "dtype": mx.bfloat16, "probe": True, "on": True, **cell}
    monkeypatch.setattr(attention.nax, "nax_available", lambda: c["on"])
    monkeypatch.setattr(attention, "_SPLIT_TREE_PROBES", {":nax": c["probe"]})
    monkeypatch.setattr(attention, "_split_tree_nax", lambda *args: "nax")
    monkeypatch.setattr(attention, "split_verify_attention", lambda *args, mask, tree_rows: "steel")
    q, k = mx.zeros((1, 4, c["T"], c["D"]), c["dtype"]), mx.zeros((1, 2, c["S"], c["D"]), c["dtype"])
    assert attention.split_tree_attention(q, k, k, 1.0, None) == ("nax" if taken else "steel")


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch, heads, kv, rows, dim", [
    (1, 32, 2, 8, 128), (1, 32, 2, 16, 128), (1, 8, 8, 8, 64), (2, 16, 4, 8, 256), (2, 12, 3, 4, 64),
])
def test_specialized_steel_tree_mask(monkeypatch, batch, heads, kv, rows, dim, dtype):
    from unsloth_zoo.mlx import matmul

    if not matmul.lane_qmm_available() or not attention.split_verify_attention_available():
        pytest.skip(reason="requires Metal SIMD attention and lane kernels")
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.setattr(attention, "_tree_pipeline_ready", lambda *_: True)
    kernels = attention._split_verify_kernels
    calls = []

    def trace(masked=False, tree_rows=0):
        calls.append(tree_rows)
        return kernels(masked, tree_rows)

    for length in (256, 259):
        q = _split_rn((batch, rows, heads, dim), 10, dtype).transpose(0, 2, 1, 3)
        k, v = (_split_rn((batch, kv, length + 7, dim), seed, dtype)[:, :, :length] for seed in (11, 12))
        scale = dim ** -0.5
        key, row = mx.arange(length)[None, :], mx.arange(rows)[:, None]
        chain = (key >= 35 + row) & (key <= length - rows + row)
        tree = (key >= 35 + row) & ((key <= length - rows) | (key == length - rows + row))
        tree[2] = False
        tree[rows - 1] = key[0] == length - 1
        for mask in (chain, tree):
            if batch > 1:
                mask = mx.stack([mask, mask[::-1]])
            expected = attention.split_verify_attention(q, k, v, scale, mask=mask)
            with monkeypatch.context() as mp:
                mp.setattr(attention, "_split_verify_kernels", trace)
                actual = attention.split_tree_attention(q, k, v, scale, mask)
                assert rows in calls
                calls.clear()
                assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()


@pytest.mark.parametrize("passed", [False, True])
def test_specialized_steel_tree_warms_only_during_load(monkeypatch, passed):
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.setattr(attention, "_TREE_PIPELINES", set())
    calls, evaluated = [], []
    evaluate = mx.eval

    def probe(key, module, function, available, *, args):
        calls.append(function)
        return passed

    def launch(*args, mask, tree_rows=0):
        calls.append((tree_rows, mask.shape[-1]))
        return mx.array(tree_rows)

    def eval_output(out):
        evaluate(out)
        evaluated.append(out.item())

    monkeypatch.setattr(mx, "eval", eval_output)
    monkeypatch.setattr(nax, "kernel_probe_passed", probe)
    monkeypatch.setattr(attention, "split_verify_attention", launch)
    q = mx.zeros((1, 8, 8, 128), mx.float16)

    def attend(rows, length):
        k = mx.zeros((1, 1, length, 128), q.dtype)
        return attention.split_tree_attention(q[:, :, :rows], k, k, 1.0, mx.ones((rows, length), mx.bool_))

    mx.eval(attend(8, 63))
    assert calls == [(0, 63)]
    with attention.warm_tree_attention():
        mx.eval(attend(8, 63))
    assert calls == [(0, 63), (0, 63), "probe_split_tree_steel"] + ([(8, 64), (8, 65)] if passed else [])
    assert evaluated == ([0, 0, 8, 8] if passed else [0, 0])
    calls.clear()
    evaluate(attend(8, 96), attend(8, 97), attend(4, 97))
    assert calls == [(8 if passed else 0, 96), (8 if passed else 0, 97), (0, 97)]


def test_specialized_steel_tree_source(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(nax, "_mlx_kernel_header", lambda *_: "// steel")
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kwargs: kwargs)
    kernel, _ = attention._split_verify_kernels.__wrapped__(True, 8)
    assert "#define TREE_ROWS 8" in kernel["header"]
    assert "@MASK_" not in kernel["source"] and "true, true>" in kernel["source"]


@pytest.mark.parametrize("heads, kv, rows, mask_batch, has_nax", [
    (32, 2, 7, True, False), (24, 4, 8, True, False), (8, 8, 8, False, False), (8, 8, 8, True, True),
])
def test_specialized_steel_tree_geometry(monkeypatch, heads, kv, rows, mask_batch, has_nax):
    monkeypatch.setattr(nax, "nax_available", lambda: has_nax)
    monkeypatch.setattr(attention, "_tree_pipeline_ready", lambda *_: True)
    q = mx.zeros((2, heads, rows, 128), mx.float16)
    k = mx.zeros((2, kv, 35, 128), mx.float16)
    mask = mx.ones((2, rows, 35) if mask_batch else (rows, 35), mx.bool_)
    assert attention._split_tree_steel_rows(q, k, mask) == 0


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch,heads,kv,rows,dim", [
    (1, 24, 4, 8, 256), (1, 24, 4, 16, 256), (2, 12, 3, 4, 128), (2, 4, 4, 8, 64),
])
def test_specialized_invariant_tree_keeps_path_bits(monkeypatch, dtype, batch, heads, kv, rows, dim):
    from unsloth_zoo.mlx import matmul

    if not matmul.lane_qmm_available() or nax.nax_available():
        pytest.skip(reason="requires non-NAX Metal lane kernels")
    monkeypatch.setattr(attention, "_tree_pipeline_ready", lambda *_: True)
    kernels = attention._invariant_kernels
    calls = []

    def trace(half_weights=False, wide=False, tree_rows=0):
        calls.append(tree_rows)
        return kernels(half_weights, wide, tree_rows)

    q = _split_rn((batch, rows, heads, dim), 13, dtype).transpose(0, 2, 1, 3)
    scale = dim ** -0.5
    for prefix in (270, 529):
        length = prefix + rows
        k, v = (_split_rn((batch, kv, length + 9, dim), seed, dtype)[:, :, :length] for seed in (14, 15))
        for parents in ([i - 1 for i in range(rows)], [-1, *[(i - 1) // 2 for i in range(1, rows)]]):
            paths = []
            for i, parent in enumerate(parents):
                paths.append((paths[parent] if parent >= 0 else []) + [i])
            path = mx.array([p + [0] * (rows - len(p)) for p in paths], mx.int32)
            depth = mx.array([len(p) - 1 for p in paths], mx.int32)
            want = attention.invariant_attention(q, k, v, scale, depth, path, tree_rows=0)
            with monkeypatch.context() as mp:
                mp.setattr(attention, "_invariant_kernels", trace)
                got = attention.invariant_attention(q, k, v, scale, depth, path)
                assert rows in calls
                calls.clear()
                assert mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()


@pytest.mark.parametrize("rows, has_tree, frag", [(7, True, 8), (8, False, 8), (8, True, 16)])
def test_specialized_invariant_tree_fallback(monkeypatch, rows, has_tree, frag):
    class Fallback(Exception):
        pass

    def original_only(*args, tree_rows=0):
        assert tree_rows == 0
        raise Fallback

    monkeypatch.setattr(attention, "_invariant_kernels", original_only)
    monkeypatch.setattr(attention, "_invariant_frag", lambda: frag)
    monkeypatch.setattr(attention, "_tree_pipeline_ready", lambda *_: True)
    q = mx.zeros((1, 4, rows, 128), mx.float16)
    k = mx.zeros((1, 4, rows + 272, 128), mx.float16)
    tree = (mx.arange(rows), mx.zeros((rows, rows), mx.int32)) if has_tree else ()
    with pytest.raises(Fallback):
        attention.invariant_attention(q, k, k, 1.0, *tree)


@pytest.mark.parametrize("passed", [False, True])
def test_specialized_invariant_tree_warms_only_during_load(monkeypatch, passed):
    monkeypatch.setattr(attention, "_TREE_PIPELINES", set())
    monkeypatch.setattr(attention, "_invariant_frag", lambda: 8)
    calls = []

    def child(key, module, probe, available, *, args):
        calls.append((probe, args))
        return passed

    def warm(signatures, *, compare):
        calls.append(compare)

    class Launched(Exception):
        pass

    def kernels(*args, tree_rows=0):
        calls.append(tree_rows)
        raise Launched

    monkeypatch.setattr(nax, "kernel_probe_passed", child)
    monkeypatch.setattr(attention, "probe_invariant_tree", warm)
    monkeypatch.setattr(attention, "_invariant_kernels", kernels)

    def attend(rows, dtype=mx.float16, keys=259):
        q = mx.zeros((1, 8, rows, 256), dtype)
        k = mx.zeros((1, 2, keys, 256), dtype)
        with pytest.raises(Launched):
            attention.invariant_attention(q, k, k, 1.0, mx.arange(rows, dtype=mx.int32),
                                          mx.zeros((rows, rows), mx.int32))

    attend(8)
    assert calls == [0]
    with attention.warm_tree_attention():
        attend(8)
    assert calls == [0, 0, ("warm", ((("float16", 8, 256, 4),),))] + ([False] if passed else [])
    calls.clear()
    attend(8, keys=512)
    attend(8, mx.bfloat16)
    attend(16)
    assert calls == [8 if passed else 0, 0, 0]


def test_specialized_invariant_tree_source(monkeypatch):
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kwargs: kwargs)
    prefix, _, reduce = attention._invariant_kernels.__wrapped__(tree_rows=8)
    assert all(fragment in prefix["source"] for fragment in (
        "constexpr int L = 8;", "const bool full = k0 + S <= _invariant_bound(N - L);",
        "for (int f = f0; f < f0 + FM;", "full ? S : _invariant_bound",
    ))
    assert all(fragment in reduce["source"] for fragment in (
        "float4 num = 0.0f;", "(const device float4*)partials", "(const device float4*)tail",
        "(device vec<T, 4>*)out",
    ))


@pytest.mark.parametrize("batch, rows, keys, on, pays", [
    (2, 8, 300, True, True), (4, 5, 2063, True, False), (4, 8, 300, True, False), (4, 8, 2063, True, True), (3, 10, 300, True, True), (4, 8, 300, False, True),
])
def test_split_batch_pays_where_it_beat_regrouped_heads(monkeypatch, batch, rows, keys, on, pays):
    from unsloth_zoo.mlx import attention

    monkeypatch.setattr(attention.nax, "nax_available", lambda: on)
    monkeypatch.setattr(attention, "_SPLIT_TREE_PROBES", {":nax": True})
    assert attention.split_batch_pays(batch, mx.bfloat16, 128, rows, keys) == pays


@pytest.mark.parametrize("nax_kernel", [False, True])
def test_split_verify_expands_shared_masks_before_launch(monkeypatch, nax_kernel):
    q = mx.zeros((2, 32, 8, 128), mx.bfloat16)
    k = mx.zeros((2, 2, 2049, 128), mx.bfloat16)
    mask = mx.arange(2049)[None] <= mx.arange(8)[:, None] + 2041
    def capture(**kwargs):
        return kwargs["inputs"][-1]

    monkeypatch.setattr(attention, "_split_verify_reduce", lambda outputs, *_: outputs)
    monkeypatch.setattr(attention, "_split_tree_nax_kernel", lambda: capture)
    monkeypatch.setattr(attention, "_split_verify_kernels", lambda *_: (capture,))
    for source in (mask, mx.stack([mask, mask[::-1]])[:, None]):
        got = (attention._split_tree_nax(q, k, k, 1.0, source) if nax_kernel else
               attention.split_verify_attention(q, k, k, 1.0, mask=source))
        assert got.shape == (2, 8, 2049) and mx.all(got[:, None] == source).item()


@pytest.mark.parametrize("kernel", ["_centered_join", "_prepared_heads"])
def test_glimmer_remembers_rejected_kernels_but_not_failed_buffers(monkeypatch, kernel):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from unsloth_zoo.mlx import inference

    x = mx.zeros((1, 1, 128))
    w = mx.zeros((128,))
    if kernel == "_prepared_heads":
        norm = pytest.importorskip("mlx_vlm.models.muse_glimmer.language").RMSNormNoScale(1e-5)
        layer = SimpleNamespace(qk_norm=norm, n_heads=1, n_kv_heads=1, head_dim=128, qk_scale_factor=1.0)
        probe = functools.partial(inference._heads_prepare, layer, 1, 1, x, x, None, None, None)
    else:
        probe = functools.partial(inference._centered_joins, x, x, w, w)
    monkeypatch.setattr(inference, "_CENTERED_VERDICTS", {})
    launch = Mock(side_effect=RuntimeError("[METAL] Command buffer execution failed"))
    monkeypatch.setattr(inference, kernel, launch)
    with pytest.raises(RuntimeError, match="Command buffer"):
        probe()
    launch.side_effect = RuntimeError("[metal::Device] Unable to build metal library")
    assert not probe() and not probe()
    assert launch.call_count == 2


def test_glimmer_rechecks_rms_norm_after_preparing_heads(monkeypatch):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import inference

    norm = pytest.importorskip("mlx_vlm.models.muse_glimmer.language").RMSNormNoScale(1e-5)
    layer = SimpleNamespace(qk_norm=norm, n_heads=1, n_kv_heads=1, head_dim=128, qk_scale_factor=1.0)
    x = mx.ones((1, 1, 128))
    probe = functools.partial(inference._heads_prepare, layer, 1, 1, x, x, None, None, None)
    monkeypatch.setattr(inference, "_CENTERED_VERDICTS", {})
    monkeypatch.setattr(inference, "_prepared_heads", lambda layer, q, k, *args: (norm(q[:, :, None]), norm(k[:, :, None])))
    monkeypatch.setattr(inference, "_gated_prologue", lambda layer, q, k, *args: (q, k))
    assert probe()
    with monkeypatch.context() as patch:
        patch.setattr(mx.fast, "rms_norm", lambda x, *_: -x)
        assert mx.array_equal(norm(x), -x).item()
        assert not probe()
    assert probe()


def test_split_verify_attention_supported_guards(split_verify_env, monkeypatch):
    env, z = split_verify_env, lambda *s, dt=mx.bfloat16: mx.zeros(s, dt)
    q, k, v = z(1, 32, 4, 128), z(1, 2, 2051, 128), z(1, 2, 2051, 128)
    q16, k16, v16 = (x.astype(mx.float16) for x in (q, k, v))
    sup = env.attention.split_verify_attention_supported
    assert sup(q, k, v, window_size=2048) and sup(q, k, v, window_size=-1)
    assert sup(q16, k16, v16, window_size=2048)
    assert not sup(q[:, :, :1], k, v, window_size=2048) and not sup(z(1, 32, 17, 128), k, v, window_size=2048)
    partial = (z(1, 32, 4, 80), z(1, 2, 2051, 80), z(1, 2, 2051, 80))
    monkeypatch.setattr(env.attention, "_SPLIT_VERIFY_HEAD_DIMS", env.attention._SPLIT_VERIFY_HEAD_DIMS | {80})
    assert not sup(*partial, window_size=2048)
    assert not sup(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32))
    assert not sup(q, k, v, window_size=0) and not sup(q, k, v, sinks=z(16))
    assert not sup(q, k, v, sinks=z(32, dt=mx.float32)) and not sup(q16, k16, v16, sinks=z(32, dt=mx.float32))
    assert not sup(q, z(1, 3, 2051, 128), z(1, 3, 2051, 128)) and not sup(q[:, :0], k, v)
    with pytest.raises(ValueError, match="sinks"):
        mx.fast.scaled_dot_product_attention(q16, k16, v16, scale=128 ** -0.5, mask="causal",
                                             sinks=z(32, dt=mx.float32))


def test_split_verify_routes_sliding_caches_and_prefill_tails(split_verify_env):
    from mlx_lm.models import cache as lm
    from mlx_vlm.models import cache as vlm

    env, W, D, H, HKV, scale = split_verify_env, 64, 128, 32, 2, 128 ** -0.5
    wrapper = vlm.RotatingKVCache.make_mask
    rot_contract = {"mlx_vlm.models.cache": {
        "RotatingKVCache.make_mask": env.inference._ast_fingerprint(wrapper._unsloth_exact_route_of),
    }}
    assert env.inference._bindings_intact(env.inference._resolved_bindings(rot_contract, report=False))
    env.attention.install_fused_attention()
    assert vlm.RotatingKVCache.make_mask is wrapper

    def check(cache, rows, keys):
        q = _split_rn((1, H, rows, D), 5)
        mask = cache.make_mask(rows, return_array=False, window_size=W)
        k, v = cache.update_and_fetch(*(_split_rn((1, HKV, rows, D), i) for i in (6, 7)))
        env.calls.clear()
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        assert env.calls == [(rows, keys, W)]
        _assert_no_worse_than_stock(out, q, k, v, scale, window_size=W, rows=(0, rows - 1))
        return q, k, v, mask

    for cls in (vlm.RotatingKVCache, lm.RotatingKVCache):
        q, k, v, mask = check(_split_rot(cls, W, HKV, D, wrap=True), 4, W + 3)
    env.calls.clear()
    bad_mask = env.attention._VerifyWindowMask(mask[:, :-1], W, W - 1, 4)
    mx.eval(mx.fast.scaled_dot_product_attention(q, k[:, :, :-1], v[:, :, :-1], scale=scale, mask=bad_mask))
    assert env.calls == []

    for cls in (vlm.KVCache, lm.KVCache, getattr(vlm, "RaggedKVCache", vlm.KVCache)):
        check(_split_kv(cls, 300, HKV, D), 4, 304)
    for rows in (2, 8, 16):
        check(_split_rot(vlm.RotatingKVCache, W, HKV, D), rows, W - 1 + rows)


@pytest.mark.parametrize("cell,B,D,H,HKV,T,S,use_sinks,want_routed", [
    ("t4_native_mlx_split", 1, 128, 32, 2, 4, 304, False, False),
    ("t12_short_k_native", 1, 128, 32, 2, 12, 200, False, False),
    ("t9_below_min_stock", 1, 128, 32, 2, 9, 255, False, False),
    ("t9_at_min_routed", 1, 128, 32, 2, 9, 256, False, True),
    ("t16_wide_routed", 1, 128, 32, 2, 16, 316, False, True),
    ("t16_one_split_stock", 4, 128, 32, 32, 16, 256, False, False),
    ("t16_two_splits_routed", 3, 128, 32, 32, 16, 256, False, True),
    ("t4_sinks_routed", 1, 128, 32, 2, 4, 304, True, True),
    ("t4_short_k_routed", 1, 128, 32, 2, 4, 64, False, True),
    ("t4_short_k_fp16", 1, 128, 32, 2, 4, 64, False, True),
    ("t8_rows_gqa_gt_128_routed", 1, 128, 48, 2, 8, 304, False, True),
    ("t4_hkv1_off_nax_routed", 1, 128, 16, 1, 4, 304, False, None),
    ("gpt_oss_sinks", 1, 64, 64, 8, 8, 128, True, True),
    ("long_d256_mqa_stock", 1, 256, 16, 1, 8, 8192, False, False),
    ("long_d256_mqa_two_tiles", 1, 256, 16, 1, 4, 8192, False, None),
    ("d256_mqa_at_key_limit", 1, 256, 16, 1, 8, 1024, False, None),
    ("long_d256_mqa_sinks", 1, 256, 16, 1, 8, 8192, True, True),
    ("long_d128_mqa", 1, 128, 16, 1, 8, 8192, False, None),
    ("long_d256_grouped", 1, 256, 64, 2, 8, 8192, False, True),
])
def test_split_verify_full_causal_dispatch_cells(split_verify_env, cell, B, D, H, HKV, T, S, use_sinks, want_routed):
    dtype = mx.float16 if cell == "t4_short_k_fp16" else mx.bfloat16
    q = _split_rn((B, H, T, D), 10, dtype)
    k, v = (_split_rn((B, HKV, S, D), seed, dtype) for seed in (11, 12))
    sinks = mx.linspace(-4, 4, H).astype(dtype) if use_sinks else None
    expected = not split_verify_env.attention._stock_runs_nax() if want_routed is None else want_routed
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask="causal", sinks=sinks)
    mx.eval(out)
    if cell in ("gpt_oss_sinks", "t16_two_splits_routed"):
        for batch in zip(out, q, k, v):
            _assert_no_worse_than_stock(*(x[None] for x in batch), D ** -0.5, sinks=sinks, rows=(0, T - 1))
    assert split_verify_env.calls == ([(T, S, -1)] if expected else []), cell


def test_split_verify_runtime_compile_disabled(split_verify_env, monkeypatch):
    q, k = mx.zeros((1, 2, 15, 64), mx.bfloat16), mx.ones((1, 2, 320, 64), mx.bfloat16)
    for _ in range(2):
        with mx.config.scoped_update(MLX_METAL_RUNTIME_COMPILE=0), monkeypatch.context() as patch:
            patch.setattr(split_verify_env.inference, "_transformed", lambda *a, **kw: pytest.fail("disabled runtime traced"))
            patch.setattr(attention, "split_verify_attention_ready", lambda: pytest.fail("disabled runtime probed"))
            out = mx.fast.scaled_dot_product_attention(q, k, k, scale=0.125, mask="causal")
            assert mx.array_equal(out, mx.ones_like(q)).item() and not split_verify_env.calls
        mx.eval(mx.fast.scaled_dot_product_attention(q, k, k, scale=0.125, mask="causal"))
        assert split_verify_env.calls.pop() == (15, 320, -1)


def test_split_verify_guards_and_cached_probe(split_verify_env, monkeypatch):
    from mlx_vlm.models.cache import RotatingKVCache
    from unsloth_zoo.mlx import nax, utils

    env, W, D, H, HKV, scale = split_verify_env, 64, 128, 32, 2, 128 ** -0.5
    q4 = _split_rn((1, H, 4, D), 5)
    k, v = (_split_rn((1, HKV, 67, D), i) for i in (11, 12))

    def sdpa(q, k, v, mask):
        mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask))

    for keep, padding in ((4, None), (0, "left_padding"), (0, "right_padding")):
        cache = _split_rot(RotatingKVCache, W, HKV, D, keep=keep)
        if padding:
            setattr(cache, padding, mx.array([1]))
        mask = cache.make_mask(4, window_size=W)
        kb, vb = cache.update_and_fetch(*(_split_rn((1, HKV, 4, D), i) for i in (6, 7)))
        sdpa(q4, kb, vb, mask)
    probes = []
    monkeypatch.setattr(env.attention, "_SPLIT_VERIFY_PROBE", None)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *a: probes.append(a[2]) or False)
    with monkeypatch.context() as patch:
        patch.setenv("UNSLOTH_MLX_SPLIT_VERIFY_ATTENTION", "0")
        sdpa(q4, k, v, "causal")
    with monkeypatch.context() as patch:
        patch.setattr(utils, "mlx_training_patches_active", lambda: True)
        sdpa(q4, k, v, "causal")
    assert not probes
    for _ in range(2):
        sdpa(q4, k, v, "causal")
    assert env.calls == [] and probes == ["probe_split_verify_steel"]


def test_split_verify_mask_tag_invalidated(split_verify_env, monkeypatch):
    from mlx_vlm.models import cache as caches

    A, W = split_verify_env.attention, 64
    def mask(cache):
        return cache.make_mask(4, window_size=W, return_array=False)

    rot = caches.RotatingKVCache
    tagged = mask(_split_rot(rot, W, 2, 64))
    assert isinstance(tagged, A._VerifyWindowMask)
    tagged[1, -1] = True
    assert tagged._unsloth_window is None
    tagged = mask(_split_rot(rot, W, 2, 64))
    tagged &= mx.ones_like(tagged)
    assert getattr(tagged, "_unsloth_window", None) is None
    overridden = type("OtherCache", (rot,), {"make_mask": lambda self, *a, **kw: rot.make_mask(self, *a, **kw)})
    assert type(mask(_split_rot(overridden, W, 2, 64))) is mx.array
    for cls, make in ((rot, lambda t: _split_rot(t, W, 2, 64)), (caches.KVCache, lambda t: _split_kv(t, 300, 2, 64))):
        def fetch(self, k, v):
            return cls.update_and_fetch(self, k, v)
        subclass = type("OverrideFetch", (cls,), {"update_and_fetch": fetch})
        assert type(mask(make(subclass))) is mx.array
    with monkeypatch.context() as patch:
        helper = caches.create_causal_mask
        patch.setattr(caches, "create_causal_mask", lambda *a, **kw: helper(*a, **kw))
        assert type(mask(_split_rot(rot, W, 2, 64))) is mx.array
    helper = caches.create_attention_mask
    monkeypatch.setattr(caches, "create_attention_mask", lambda *a, **kw: helper(*a, **kw))
    assert type(mask(_split_kv(caches.KVCache, 300, 2, 64))) is mx.array


@pytest.mark.parametrize("T,S,window,sink_grad", [(4, 67, -1, False), (4, 67, 64, False), (16, 316, -1, False), (4, 67, 64, True)])
def test_split_verify_transforms_use_stock(split_verify_env, tmp_path, T, S, window, sink_grad):
    q, k, v = (_split_rn(shape, i) for i, shape in enumerate(((1, 32, T, 64), (1, 2, S, 64), (1, 2, S, 64))))
    mask = "causal" if window < 0 else split_verify_env.attention._VerifyWindowMask(_sliding_mask(4, 67, window), window, 63, 4)
    inputs = q, k, v, _split_rn((32,), 3)
    def bind(sdpa):
        return lambda q, k, v, s: sdpa(q, k, v, scale=0.125, mask=mask, sinks=s)
    routed, stock = map(bind, (mx.fast.scaled_dot_product_attention, split_verify_env.attention._NATIVE_SDPA))
    mx.eval(routed(*inputs))
    assert split_verify_env.calls == [(T, S, window)]
    split_verify_env.calls.clear()
    for shapeless in (False, True):
        args = (q, k, v, None) if shapeless else inputs
        assert mx.array_equal(mx.compile(routed, shapeless=shapeless)(*args), stock(*args)).item()
    path = str(tmp_path / "sdpa.mlx")
    mx.export_function(path, routed, *inputs)
    assert mx.array_equal(mx.import_function(path)(*inputs)[0], stock(*inputs)).item()
    if sink_grad:
        got, want = [mx.grad(lambda s: call(q, k, v, s).sum())(inputs[-1]) for call in (routed, stock)]
    else:
        got, want = [mx.grad(lambda q: call(q, k, v, None).sum())(q) for call in (routed, stock)]
    assert mx.array_equal(got, want).item()
    assert not split_verify_env.calls


@pytest.mark.parametrize("size,sliding,extent,opts", [
    (255, 0, 8, {"heads": 6, "padding": (0, 260)}),
    (256, 0, 8, {"heads": 6, "padding": (0, 261), "strided": True}),
    (257, 0, 8, {"heads": 6, "padding": (3, 120)}),
    (263, 0, 8, {"heads": 6, "padding": (0, 270), "strided": True}),
    (264, 0, 8, {"heads": 6}),
    (300, 0, 8, {"heads": 6, "dtype": mx.float32, "padding": (5, 305), "strided": True}),
    (513, 0, 8, {"heads": 6}),
    (519, 0, 8, {"heads": 6}),
    (300, 260, 260, {"heads": 6, "padding": (0, 180)}),
    (300, 260, 8, {"heads": 6, "padding": (10, 0)}),
    (263, 8, 16, {"heads": 6}),
    (260, 0, 8, {"heads": 6, "before": 5}),
    (300, 0, 8, {"heads": 6, "d_rel": 17}),
    (300, 0, 8, {"heads": 6, "d_rel": 32, "padding": (4, 150)}),
    (10, 0, 4, {"heads": 1, "kv_heads": 1, "d_rel": 1, "padding": (2,)}),
])
def test_banded_mask_t1_matches_stock_mask_bitwise(size, sliding, extent, opts):
    producer = pytest.importorskip("mlx_vlm.models.inkling.language")
    from unsloth_zoo.mlx import attention

    opts = dict(opts)
    before = opts.pop("before", 0)
    strided = bool(opts.get("strided", False))
    _, k, _, rel, proj, sinks, sliding, extent, padding = _relative_operands(
        1, size - 1, sliding, extent, head_dim = 32, d_rel = opts.pop("d_rel", 4), **opts)
    if strided:
        proj = mx.contiguous(proj.T).T
        sinks = mx.contiguous(mx.concatenate([sinks, sinks + 1], axis = 1))[:, ::2]
    offset = size - 1 - before
    expected = mx.concatenate([
        producer.banded_additive_mask(rel, proj, offset, size, sliding, extent,
                                      left_padding = padding, shape_ref = k[:, :, :size]),
        sinks,
    ], axis = -1)
    actual = attention.banded_mask_with_sink(rel, proj, sinks, offset, size, sliding, extent, padding)
    mx.eval(actual, expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()


def test_banded_mask_t1_fuses_sink_and_respects_fallbacks(banded_case, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from mlx_vlm.models.cache import QuantizedKVCache

    case = banded_case
    language, inference, attention = case.language, case.inference, case.attention
    case.install()
    layer = case.layer
    layer.rel_proj = (0.3 * mx.random.normal((4, 8), key = mx.random.key(31))).astype(mx.bfloat16)
    layer.sink_proj = lambda x: (0.4 * mx.random.normal((*x.shape[:2], layer.n_heads), key = mx.random.key(32))).astype(x.dtype)
    base_heads = layer._prepare_heads
    layer._prepare_heads = lambda x, k, v: (
        *base_heads(x, k, v)[:3],
        (0.3 * mx.random.normal((*x.shape[:2], layer.n_heads, 4), key = mx.random.key(41))).astype(x.dtype),
    )

    fused_calls = []
    fused_fn = attention.banded_mask_with_sink
    monkeypatch.setattr(attention, "banded_mask_with_sink", lambda *a: fused_calls.append(1) or fused_fn(*a))

    def run(target, x, cache, *, expect_fused, expect_delegated, expect_guards):
        expected = case.stock(target, x, cache)
        fused_calls.clear()
        case.delegates.clear()
        case.guards.clear()
        actual = target(x, cache = cache)
        assert (len(fused_calls), len(case.delegates), len(case.guards)) == (expect_fused, expect_delegated, expect_guards)
        assert actual.dtype == expected.dtype
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()
        return actual

    with inference.proven_banded_attention(layer):
        for size in (257, 263, 300):
            run(layer, *case.inputs(size = size, tokens = 1), expect_fused = 1, expect_delegated = 1, expect_guards = 0)
        run(layer, *case.inputs(size = 300, tokens = 1, dtype = mx.float32), expect_fused = 1, expect_delegated = 1, expect_guards = 0)
        with monkeypatch.context() as patch:
            patch.setattr(language, "_ATTENTION_TILE_BYTES", 2 * 2 * 15 * 2)
            run(layer, *case.inputs(size = 14, tokens = 2), expect_fused = 2, expect_delegated = 2, expect_guards = 0)
        clipped = language.Attention(layer.config, 0)
        clipped.set_dtype(mx.bfloat16)
        clipped.rel_proj = mx.contiguous(layer.rel_proj[:, :clipped.rel_extent])
        clipped.eval()
        mx.eval(clipped.rel_proj)
        with inference.proven_banded_attention(clipped):
            run(clipped, *case.inputs(size = 4, tokens = 1, padding = None), expect_fused = 1, expect_delegated = 1, expect_guards = 0)
        layer.sliding = 4
        with monkeypatch.context() as patch:
            patch.setitem(layer, "rel_proj", mx.ones((4, 8), mx.bfloat16))
            patch.setattr(layer, "_prepare_heads", base_heads)
            patch.setattr(layer, "sink_proj", lambda x: mx.full((*x.shape[:2], layer.n_heads), -mx.inf, x.dtype))
            out = run(layer, *case.inputs(size = 4, tokens = 1, padding = None), expect_fused = 1, expect_delegated = 0, expect_guards = 1)
            assert (out == 0).all().item()
            patch.setattr(layer, "sink_proj", lambda x: mx.full((*x.shape[:2], layer.n_heads), -mx.inf, mx.bfloat16))
            out_fb = run(layer, *case.inputs(size = 4, tokens = 1, dtype = mx.float32, padding = None),
                         expect_fused = 0, expect_delegated = 0, expect_guards = 1)
            assert (out_fb == 0).all().item()
        layer.sliding = 0
        run(layer, *case.inputs(size = 20, tokens = 2), expect_fused = 0, expect_delegated = 1, expect_guards = 0)
        x_pack, _ = case.inputs(size = 1, tokens = 1, batch = 1, padding = None)
        expected_pack = case.stock(layer, x_pack, (QuantizedKVCache(group_size = 32, bits = 8), None))
        fused_calls.clear()
        case.delegates.clear()
        case.guards.clear()
        actual_pack = layer(x_pack, cache = (QuantizedKVCache(group_size = 32, bits = 8), None))
        assert (len(fused_calls), len(case.delegates), len(case.guards)) == (0, 0, 0)
        assert mx.array_equal(actual_pack.view(mx.uint8), expected_pack.view(mx.uint8)).item()
        x_pad, (c_pad, _) = case.inputs(size = 20, tokens = 1, padding = (1, 2))
        c_pad.left_padding = c_pad.left_padding.astype(mx.int64)
        run(layer, x_pad, (c_pad, None), expect_fused = 0, expect_delegated = 1, expect_guards = 0)
        run(layer, *case.inputs(size = 20, tokens = 1, dtype = mx.float16), expect_fused = 0, expect_delegated = 0, expect_guards = 1)
        with monkeypatch.context() as patch:
            patch.setattr(layer, "sink_proj", lambda x: mx.ones((*x.shape[:2], layer.n_heads), mx.bfloat16))
            run(layer, *case.inputs(size = 20, tokens = 1, dtype = mx.float32), expect_fused = 0, expect_delegated = 1, expect_guards = 0)
        with monkeypatch.context() as patch:
            cat = mx.concatenate
            patch.setattr(mx, "concatenate", lambda cols, axis = 0: cat(cols, axis = axis))
            run(layer, *case.inputs(size = 20, tokens = 1), expect_fused = 0, expect_delegated = 0, expect_guards = 1)
        for d_rel, fused in ((32, 1), (33, 0)):
            rel_layer = language.Attention(language.TextConfig.from_dict({**vars(layer.config), "d_rel": d_rel}), 5)
            rel_layer.set_dtype(mx.bfloat16)
            rel_layer.eval()
            with inference.proven_banded_attention(rel_layer):
                run(rel_layer, *case.inputs(size = 20, tokens = 1), expect_fused = fused, expect_delegated = 1, expect_guards = 0)
        x1, c1 = case.inputs(size = 20, tokens = 1)
        s1 = layer.sink_proj(x1)
        k1 = mx.random.normal((2, 1, 20, 32), key = mx.random.key(81)).astype(mx.bfloat16)
        v1 = mx.random.normal((2, 1, 20, 32), key = mx.random.key(82)).astype(mx.bfloat16)
        mx.eval(x1, s1, k1, v1)
        def through_s(s):
            with monkeypatch.context() as patch:
                patch.setattr(layer, "sink_proj", lambda _: s)
                return layer(x1, cache = c1)
        def through_k(ka):
            return layer(x1, cache = (SimpleNamespace(left_padding = None, update_and_fetch = lambda k, v: (ka, v1)), None))
        def eval_transform(fn):
            try:
                out = fn()
                mx.eval(*out)
                return None, out
            except Exception as err:
                return type(err), None
        saved_s, saved_k = str(tmp_path / "bm_t1_s.mlxfn"), str(tmp_path / "bm_t1_k.mlxfn")
        for fn in (
            lambda: [mx.grad(lambda s: through_s(s).astype(mx.float32).sum())(s1)],
            lambda: mx.jvp(through_s, [s1], [mx.ones_like(s1)])[1],
            lambda: [mx.vmap(through_s)(mx.stack([s1, 2 * s1]))],
            lambda: [mx.compile(through_s)(s1)],
            lambda: (mx.export_function(saved_s, through_s, s1), mx.import_function(saved_s)(s1))[1],
            lambda: [mx.grad(lambda ka: through_k(ka).astype(mx.float32).sum())(k1)],
            lambda: [mx.vmap(through_k)(mx.stack([k1, 2 * k1]))],
            lambda: [mx.compile(through_k)(k1)],
            lambda: (mx.export_function(saved_k, through_k, k1), mx.import_function(saved_k)(k1))[1],
        ):
            fused_calls.clear()
            got_err, got = eval_transform(fn)
            assert not fused_calls
            with monkeypatch.context() as patch:
                patch.setenv("UNSLOTH_MLX_PROVEN_BANDED_MASK", "0")
                ref_err, ref = eval_transform(fn)
            assert got_err is ref_err
            if ref_err is None:
                assert all(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item() for a, b in zip(got, ref))
        layer.train()
        run(layer, *case.inputs(size = 20, tokens = 1), expect_fused = 0, expect_delegated = 0, expect_guards = 1)
        layer.eval()
        with monkeypatch.context() as patch:
            patch.setenv("UNSLOTH_MLX_PROVEN_BANDED_MASK", "0")
            run(layer, *case.inputs(size = 20, tokens = 1), expect_fused = 0, expect_delegated = 0, expect_guards = 1)
    run(layer, *case.inputs(size = 20, tokens = 1), expect_fused = 0, expect_delegated = 0, expect_guards = 1)


@pytest.mark.parametrize("failure", ["mismatch", "build", "disabled"])
def test_banded_mask_t1_uses_stock_after_failed_probe(banded_case, monkeypatch, failure):
    case = banded_case
    case.install()
    calls = []

    def broken(rel, proj, sink, offset, size, sliding, extent, pad):
        calls.append(size)
        if failure == "build":
            raise RuntimeError("[metal::Device] Unable to build metal library")
        return mx.zeros((*sink.shape[:3], size + 1), dtype = rel.dtype)

    monkeypatch.setattr(case.attention, "banded_mask_with_sink", broken)
    if failure == "disabled":
        monkeypatch.setenv("UNSLOTH_MLX_BANDED_MASK_T1", "0")
    with case.inference.proven_banded_attention(case.layer):
        for size in (20, 21):
            case.exercise(True, size = size, tokens = 1)
    assert calls == ([] if failure == "disabled" else [20])


def test_banded_mask_t1_trace_probe_primes_per_thread():
    import threading
    from unsloth_zoo.mlx import inference

    sample = (mx.zeros((1, 1, 1, 1, 1), mx.int16),)
    mx.eval(*sample)
    first_done = threading.Event()
    results = []

    def worker(wait):
        if wait:
            first_done.wait()
        results.append(inference._traced_arrays(*sample))
        if not wait:
            first_done.set()

    threads = [threading.Thread(target = worker, args = (wait,)) for wait in (False, True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [False, False]
