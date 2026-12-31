# SPDX-License-Identifier: AGPL-3.0-only
"""Fast Verify weight repacking on real MLX: packed tiles and records, their calibration and routes, and restore to stock."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import copy, deepcopy
from threading import Event, Thread, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import platform

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("requires real MLX", allow_module_level=True)

from mlx import nn
from unsloth_zoo.mlx import ane, generate, inference, loader, matmul, nax, offload, repack, speculative, utils

nax_only = pytest.mark.skipif(not nax.nax_available(), reason="requires NAX")


@pytest.fixture(scope="module", autouse=True)
def _reset_exact_verify_cache():
    yield
    inference._exact_verify_class.cache_clear()


def _served(widths, run):
    return copy_context().run(lambda: repack.served_widths.set(widths) and run())


def _reference(x, stock, bits):
    n, k = stock[0].shape[0], x.shape[-1]
    words = np.array(stock[0]).reshape(n, -1, 2 * bits)
    offsets = np.arange(64, dtype=np.uint32) * bits
    index, shift = offsets // 32, offsets % 32
    crossing = shift + bits > 32
    codes = words[:, :, index] >> shift
    codes[:, :, crossing] |= words[:, :, index[crossing] + 1] << (32 - shift[crossing])
    scales, biases = (np.array(a.astype(mx.float32), dtype=np.float64) for a in stock[1:])
    weights = (codes & ((1 << bits) - 1)) * scales[:, :, None] + biases[:, :, None]
    return np.array(x.astype(mx.float32), dtype=np.float64) @ weights.reshape(n, k).T


def _ulps(actual, expected):
    ulp = np.ldexp(1.0, np.maximum(np.frexp(abs(expected))[1] - 1, -126) - 7)
    return abs(np.asarray(actual.astype(mx.float32)) - expected) / ulp

def _stub_warm(monkeypatch, model):
    model.generate = lambda *a, **kw: None
    for name in ("_warm_qmv_rows", "_warm_verify_moe", "_warm_verify_gdn"):
        monkeypatch.setattr(inference, name, lambda m, **_: None)


def _qlinear(k, n, *, bits=4, group_size=64, bias=False, dtype=mx.bfloat16, freeze=False):
    p = nn.QuantizedLinear(k, n, bias=bias, group_size=group_size, bits=bits)
    p.set_dtype(dtype)
    return p.eval().freeze() if freeze else p.eval()


@nax_only
@pytest.mark.parametrize("bits", [3, 5, 6])
@pytest.mark.parametrize("n,k,few_on", [(3776, 1536, True), (3776, 1536, False), (6688, 3584, True), (16672, 5632, True), (2048, 4096, True)])
def test_held_out_repack_record_operands(monkeypatch, tmp_path, bits, n, k, few_on):
    monkeypatch.setattr(repack, "_CACHE_PATH", tmp_path)
    monkeypatch.setattr(repack, "_READY", {})
    if not few_on: monkeypatch.setattr(repack, "_few_rows_ready", lambda: False)
    assert repack.record_supported(n, k // 64, bits)
    w = mx.random.normal((n, k), key=mx.random.key(19)).astype(mx.bfloat16)
    stock = mx.quantize(w, group_size=64, bits=bits)
    selection = repack.prepare_record(stock, bits)
    assert selection is not None and (selection[1].wide == repack._FEW_ROWS) is few_on
    record, profile = selection
    x = mx.random.normal((33, k), key=mx.random.key(29)).astype(mx.bfloat16)
    token = matmul.fast_lane_verify.set(True)
    try:
        refs = [_reference(x, tuple(a[i : i + 256] for a in stock), bits) for i in range(0, n, 256)]
        ref = np.concatenate(refs, axis=1)
        assert _ulps(repack.record_low(x[:2], record, n, bits), ref[:2]).max() <= 2
        for m in (1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 32):
            if m <= 4:
                base = mx.quantized_matmul(x[:m, None], *(a[None] for a in stock),
                                           transpose=True, group_size=64, bits=bits).reshape(m, n)
            else:
                base = matmul.lane_qmm(x[:m], *stock, 64, bits)
            out = repack.record_project_rows(x[:m], record, n, bits, profile)
            if m >= 5 and profile.wide == repack._FEW_ROWS:
                parts = (x[:m],) if m <= 16 else (x[:(s := profile.extra[m - 17])], x[s:m])
                want = mx.concatenate([mx.quantized_matmul(x[:6], *stock, transpose=True, group_size=64, bits=bits)[:5] if len(p) == 5 else mx.quantized_matmul(p, *stock, transpose=True, group_size=64, bits=bits) for p in parts])
                assert mx.array_equal(out.view(mx.uint16), want.view(mx.uint16)).item(), m
                continue
            if m <= 4:
                assert mx.array_equal(out.view(mx.uint16), base.view(mx.uint16)).item(), m
            errors, stock_errors = _ulps(out, ref[:m]), _ulps(base, ref[:m])
            assert errors.max() <= (stock_errors.max() if m <= 4 else 2)
            assert errors.mean() <= (1 if m == 1 else 1.01) * stock_errors.mean()
        assert mx.array_equal(repack.record_project_rows(x, record, n, bits, profile),
                              repack.record_prefill(x, record, n, bits)).item()
    finally:
        matmul.fast_lane_verify.reset(token)


def test_verify_error_gate_floors_spacing_per_row_and_bounds_mean(monkeypatch):
    ref = np.array([[128, 2**-9], [2**-3, 2**-9]])
    stock = np.full_like(ref, 3.0)
    near_zero = 131 * 2**-16
    output = mx.array([[128, near_zero], [2**-3, 2**-9]], mx.bfloat16)
    assert repack._accurate(output, ref, stock)
    output = mx.array([[128, 2**-9], [2**-3, near_zero]], mx.bfloat16)
    assert not repack._accurate(output, ref, stock)
    assert repack._verify_error_within(2, 1.0043, 1)
    assert not repack._verify_error_within(2, 1.0051, 1)
    x = mx.arange(32)[:, None]
    profile = repack.RepackProfile((2,), (4,), (8,), (16,), extra=(8,) + (0,) * 15)
    monkeypatch.setattr(repack, "record_project", lambda x, record, n, bits, route, prepared=None, **kw: x + route[0])
    assert repack.record_project_rows(x, None, 1, 3, profile)[-1, 0].item() == 47
    y = repack.record_project_rows(x[:17], None, 1, 3, profile)
    assert mx.array_equal(y[:, 0], mx.array([*range(8, 16), *range(24, 33)])).item()
    monkeypatch.setattr(repack, "_CHECK_BLOCK_BYTES", 4 * 64 * 32)   # 32-row blocks
    a = mx.zeros((96, 64), mx.bfloat16)
    rows = lambda v: lambda r: (v[r],)
    assert repack._blocks_match(96, 64, rows(a), rows(a)) and not repack._blocks_match(96, 64, rows(a), rows(a.at[95, 0].add(1)))


@nax_only
def test_half_profile_checks_each_operands_codebooks_and_accuracy(monkeypatch):
    route = (4, "contiguous", "spread", "inline", 32)
    profile = repack.RepackProfile(("row_qmv",), ("row_qmv",), route, route)
    scales = mx.full((2, 3), 0.125, mx.bfloat16)
    biases = mx.full((2, 3), 2, mx.bfloat16)
    source = (None, scales, biases)
    chosen = repack._half_candidate(source, profile, 3, 64)
    assert chosen.short[2] == chosen.wide[2] == "half"
    assert [chosen.route(m) for m in (2, 3, 4)] == [profile.route(m) for m in (2, 3, 4)]
    assert repack._half_candidate(source, profile, 3, 128) == chosen
    assert repack._half_candidate(source, profile, 3, 32) is None
    scales[1, 2] = 2**-12
    assert repack._half_candidate(source, profile, 3, 64) is None
    scales[1, 2] = 0.125
    biases[1, 2] = 2**-14
    assert repack._half_candidate(source, profile, 3, 64) is None
    x = mx.zeros((17, 64), mx.bfloat16)
    monkeypatch.setattr(repack, "record_project", lambda v, _, n, b, route, *args, **kw:
                        mx.full((len(v), n), int(route[2:3] == ("half",)), v.dtype))
    for split in (0, 8, 9):
        folded = profile._replace(extra=(split,))
        half = folded._replace(wide=chosen.wide)
        dispatched = tuple(m for m in range(5, 18) if repack.record_project_rows(x[:m], None, 2, 3, half).any().item())
        assert repack._half_widths(folded, half, len(x)) == dispatched == tuple(range(9, 18))
        assert repack._check_profiles(x, None, 3, 64, lambda m: x[:m, :2], np.zeros((17, 2)),
                                      folded, (17,), half) == (True, False)


@nax_only
def test_calibration_samples_the_stock_serving_route(monkeypatch):
    x = mx.random.normal((3, 512), key=mx.random.key(9)).astype(mx.bfloat16)
    weights = mx.random.normal((256, 512), key=mx.random.key(11)).astype(x.dtype)
    source = mx.quantize(weights, group_size=64, bits=3)
    indices = mx.array([*range(32), *range(64, 96), *range(128, 160), *range(224, 256)])
    for cutoff in (4, 0):
        monkeypatch.setattr(inference, "_LANE_LOW_ROWS", cutoff)
        expected = (mx.quantized_matmul(x[:, None], *(a[None] for a in source), transpose=True,
                                        group_size=64, bits=3)[:, 0]
                    if cutoff else matmul.lane_qmm(x, *source, 64, 3))
        with (patch.object(inference, "_lane_rows", wraps=inference._lane_rows) as lane,
              repack._stock_baselines(source, 3) as (full, sample)):
            assert mx.array_equal(full(x), expected).item()
            assert mx.array_equal(sample(x), mx.take(expected, indices, axis=-1)).item()
            assert lane.call_count >= 2


@nax_only
def test_repack_record_cutoff_covers_wide_widths(monkeypatch):
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 32)
    monkeypatch.setattr(repack, "_inputs", lambda k, dtype: mx.zeros((32, k), dtype))
    stock = mx.quantize(mx.ones((64, 512), mx.bfloat16), group_size=64, bits=3)
    record = repack.record_pack(stock, 3)
    profile = repack._calibrate(stock, record, 64, 8, 3)
    assert profile is not None and profile.route(24) == repack._ROW_QMV
    x = mx.random.normal((24, 512), key=mx.random.key(31)).astype(mx.bfloat16)
    expected = mx.quantized_matmul(x[:, None], *(a[None] for a in stock), transpose=True, group_size=64, bits=3)[:, 0]
    assert mx.array_equal(repack.record_project_rows(x, record, 64, 3, profile), expected).item()
    project = repack.record_project
    monkeypatch.setattr(repack, "record_project", lambda v, *a, **k:
                        mx.full((24, 64), 0x8000, mx.uint16).view(v.dtype) if len(v) == 24 else project(v, *a, **k))
    assert repack._calibrate(stock, record, 64, 8, 3) is None


@nax_only
@pytest.mark.parametrize("bad,expected", [((), ("row_qmv_inline",)), ((("row_qmv_inline",),), 2),
                                          ((("row_qmv_inline",), 2), 4), (repack._ONE_ROW_ORDER, None)])
def test_one_row_takes_the_first_bitwise_reader_in_order(monkeypatch, bad, expected):
    x = mx.random.normal((1, 512), key=mx.random.key(29)).astype(mx.bfloat16)
    source = mx.quantize(mx.random.normal((96, 512), key=mx.random.key(31)).astype(x.dtype), group_size=64, bits=3)
    project = repack._project_one
    monkeypatch.setattr(repack, "_project_one", lambda v, r, n, b, route, *args:
                        mx.zeros((len(v), n), v.dtype) if route in bad else project(v, r, n, b, route, *args))
    assert repack._one_row(x, _reference(x, source, 3), source, repack.record_pack(source, 3), 96, 3) == expected


@pytest.mark.parametrize("bits", [3, 5, 6])
@pytest.mark.parametrize("kind", ["prepared", "inline"])
def test_one_row_calibration_can_select_exact_qmv(bits, kind):
    x = mx.random.normal((1, 512), key=mx.random.key(29)).astype(mx.bfloat16)
    w = mx.random.normal((96, 512), key=mx.random.key(31)).astype(x.dtype)
    source = mx.quantize(w, group_size=64, bits=bits)
    record = repack.record_pack(source, bits)
    route = (f"row_qmv_{kind}",)
    expected = repack._stock_one(x, source, bits, 64)
    with patch.object(matmul, "qmv_rows_inputs", wraps=matmul.qmv_rows_inputs) as inputs:
        actual = repack._project_one(x, record, w.shape[0], bits, route)
    assert inputs.call_count == (kind == "prepared")
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()


@nax_only
def test_repack_rank_sees_only_accurate_routes(monkeypatch):
    x = mx.ones((4, 512), mx.bfloat16)
    source = mx.quantize(mx.ones((64, 512), mx.bfloat16), group_size=64, bits=3)
    packed = repack.record_pack(source, 3)
    reference = np.zeros((4, 64))
    assert [repack._SMALL_ROWS in repack._routes(8, 3, rows) for rows in (8, 9)] == [True, False]
    lanes = [(4, "contiguous", "spread", "inline", 32), (8, "interleave", "spread", "inline", 32)]
    monkeypatch.setattr(repack, "_routes", lambda *args: (repack._SMALL_ROWS, *lanes))
    choose = lambda grouped, deep=False: repack._choose_route(x, reference, lambda v: v[:, :64], packed, 3, (2, 3), grouped, deep=deep)
    for accurate, alone, grouped in ((lanes + [repack._SMALL_ROWS], repack._SMALL_ROWS, lanes[0]),
                                     (lanes[1:], lanes[1], lanes[1]), ([], None, None)):
        monkeypatch.setattr(repack, "record_project", lambda v, p, n, b, route, **kw: (route, len(v)))
        monkeypatch.setattr(repack, "_accurate", lambda out, *_: out[0] in accurate and out[1] in (2, 3))
        assert (choose(False), choose(True), choose(False, True)) == (alone, grouped, grouped and lanes[1])
    # A reader accurate at one served width but not the other is not chosen.
    for width in (2, 3):
        monkeypatch.setattr(repack, "_accurate", lambda out, *_: out[0] == lanes[1] or out == (lanes[0], width))
        assert (choose(False), choose(True)) == (lanes[1], lanes[1])


@nax_only
@pytest.mark.parametrize("n,deep", [(64, True), (512, True), (1024, False)])
def test_repack_calibration_orders_readers_by_input_depth(monkeypatch, n, deep):
    stock = mx.quantize(mx.random.normal((n, 512), key=mx.random.key(3)).astype(mx.bfloat16), group_size=64, bits=3)
    seen = []
    monkeypatch.setattr(repack, "_choose_route", lambda *args, deep, **kwargs: seen.append(deep))
    assert repack._calibrate(stock, repack.record_pack(stock, 3), n, 8, 3) is None
    assert seen and set(seen) == {deep}


@nax_only
def test_repack_calibration_reuses_only_the_route(monkeypatch, tmp_path):
    calls = []
    route = (4, "interleave", "spread", "inline", 32)
    profile = repack.RepackProfile(route, route, repack._SMALL_ROWS, route)
    half = profile._replace(wide=(4, "interleave", "half", "inline", 32))
    def calibrate(*args, **kwargs):
        calls.append(args[-1])
        return half
    def refuse_half(x, record, bits, group_size, stock_at, reference, cached, widths, candidate):
        assert cached == profile and candidate == half
        return True, False
    monkeypatch.setattr(repack, "_CACHE_PATH", tmp_path)
    monkeypatch.setattr(repack, "_READY", {})
    monkeypatch.setattr(repack, "_calibrate", calibrate)
    monkeypatch.setattr(repack, "_check_profiles", refuse_half)
    records = []
    # Each case changes one key field of the first: value, bits, n, k, dtype, grouped.
    base = (1, 3, 96, 512, mx.bfloat16, False)
    cases = [base] + [base[:i] + (v,) + base[i + 1:] for i, v in enumerate((2, 5, 128, 1024, mx.float16, True))]
    for value, bits, n, k, dtype, grouped in cases:
        repack._READY.clear()
        source = mx.quantize(mx.full((n, k), value, dtype=dtype), group_size=64, bits=bits)
        source[1][:] = 0.125
        record, chosen = repack.prepare_record(source, bits, grouped=grouped)
        assert chosen == (profile if value == 2 else half)
        records.append(record)
    assert calls == [3, 5, 3, 3, 3, 3]
    assert not mx.array_equal(*records[:2]).item()
    assert repack.cached("shape", lambda: 1) == 1 and _served((9, 16), lambda: repack.cached("shape", lambda: 3)) == 1
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY_LOW_ROWS", str(inference._LANE_LOW_ROWS + 1))
    assert repack.cached("shape", lambda: 0) == 1
    for module, name in ((inference, "_LANE_LOW_ROWS"), (matmul, "LANE_QMM_MAX_ROWS")):
        with monkeypatch.context() as runtime:
            runtime.setattr(module, name, getattr(module, name) + 1)
            assert repack.cached("shape", lambda: 2) == 2
            repack._READY.clear()
            assert repack.cached("shape", lambda: 0) == 2


@nax_only
@pytest.mark.parametrize("bad_width", [1, 3])
def test_cached_six_bit_route_rechecks_exact_widths(monkeypatch, bad_width):
    x = mx.ones((4, 768), mx.bfloat16)
    biases = mx.zeros((64, 12), x.dtype)
    biases[:, mx.array([0, 2, 4])] = mx.array([2**25, 1, -(2**25)], x.dtype)
    source = mx.zeros((64, 144), mx.uint32), mx.zeros_like(biases), biases
    route = ("row_qmv_inline",)
    profile = repack.RepackProfile(route, route, route, route, one=1, exact=(route,) * 3)
    monkeypatch.setattr(repack, "_inputs", lambda *_: x)
    monkeypatch.setattr(repack, "cached", lambda *_: profile)
    record = repack._convert(source, 6)
    # MLX 0.32.4 aligns 6-bit fast QMV at 256. Drop the zero tail to exercise its four-value reduction.
    cancelled = repack._stock_one(x[:1, :640], (source[0][:, :120], source[1][:, :10], biases[:, :10]), 6)
    project = repack.record_project_rows
    monkeypatch.setattr(repack, "record_project_rows", lambda x, *args, **kw: (
        mx.broadcast_to(cancelled, (len(x), 64)) if len(x) == bad_width else project(x, *args, **kw)))
    monkeypatch.setattr(inference, "_exact_verify_class", inference._exact_verify_class.__wrapped__)
    with repack._stock_baselines(source, 6) as (_, expected):
        for m in range(1, 5):
            assert repack._same_bits(repack.record_project_rows(x[:m], record, 64, 6, profile), expected(x[:m])) == (m != bad_width)
    for chosen in (None, repack.RepackProfile(*[repack._ROW_QMV] * 4)):   # these weights choose their own reader
        monkeypatch.setattr(repack, "_calibrate", lambda *a, **k: chosen)
        assert (repack.prepare_record(source, 6) or (None, None))[1] is chosen


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_repack_record_layout_places_split_tails_after_the_codes(bits, group_size):
    weight = mx.random.normal((96, 512), key=mx.random.key(81)).astype(mx.bfloat16)
    codes, scales, biases = stock = mx.quantize(weight, group_size=group_size, bits=bits)
    record = repack.record_pack(stock, bits, group_size=group_size)
    groups, words_per_group = 512 // group_size, group_size * bits // 32
    blocks = record.reshape(3, groups, -1)
    for t, g in ((0, 1), (2, groups - 1)):
        rows = slice(32 * t, 32 * (t + 1))
        words = codes[rows, words_per_group * g:words_per_group * (g + 1)].reshape(-1)
        coeffs = mx.concatenate((scales[rows, g], biases[rows, g])).view(mx.uint32)
        assert mx.array_equal(blocks[t, g], mx.concatenate((words, coeffs))).item()
    borrowed = matmul.lane_unpack(record, group_size, scales.dtype, ("biases", "weight"), bits=bits)
    assert all(mx.array_equal(a, b).item() for a, b in zip(borrowed, (biases, codes), strict=True))


@nax_only
def test_inline_guard_refines_cancelling_rows_but_not_all_zero_rows(monkeypatch):
    # Only the first simdgroup's share is nonzero, so the shares add to the marker exactly.
    kernel = mx.fast.metal_kernel
    monkeypatch.setattr(repack, "_REFINE_PART", repack._REFINE_PART.replace(
        "return float2(simd_shuffle(hi, 0), simd_shuffle(lo, 0));", "return float2(t < 32 ? 4096.0f : 0.0f, 0.0f);"))
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kw: kernel(**{**kw, "name": kw["name"] + "_marked"}))
    repack._wide_kernel.cache_clear()
    try:
        w = mx.random.normal((64, 512), key=mx.random.key(5)).astype(mx.bfloat16)
        w[:8] = 0
        stock, x = mx.quantize(w, group_size=64, bits=3), mx.ones((8, 512), mx.bfloat16)
        # Rows 8 to 16 read 0.5 in the first half and -0.5 in the second: nonzero partials summing to exactly zero.
        stock[1][8:16], stock[2][8:16] = 0, mx.where(mx.arange(8) < 4, 0.5, -0.5)
        y = repack.record_lane_many(x, (repack.record_pack(stock, 3),), (64,), 3, 4, "contiguous", "spread", "inline")[0]
        expected = _reference(x, stock, 3)
        assert (expected[:, :16] == 0).all() and mx.all(y[:, :8] == 0).item() and mx.all(y[:, 8:16] == 4096).item()
        assert _ulps(y[:, 16:], expected[:, 16:]).max() <= 2
    finally:
        repack._wide_kernel.cache_clear()


@nax_only
@pytest.mark.parametrize("bits", [3, 5])
@pytest.mark.parametrize("route", [(4, "contiguous"), (8, "interleave")])
@pytest.mark.parametrize("rows,columns", [(16, 32), (12, 32), (8, 16)])
def test_inline_guard_refines_every_cancelled_output_exactly(bits, route, rows, columns):
    # Outputs cancel; the odd 65-group half keeps mirrored groups on different simdgroups.
    half, n = 65 * 64, 64
    w = mx.random.normal((n, half), key=mx.random.key(bits)).astype(mx.bfloat16)
    stock = tuple(mx.concatenate([a, a], 1) for a in mx.quantize(w, group_size=64, bits=bits))
    v = mx.random.normal((16, half), key=mx.random.key(7)).astype(mx.bfloat16)
    v[:, -64:] = 0
    x = mx.concatenate([v, -v], 1)
    x[:, -64:] = mx.random.normal((16, 64), key=mx.random.key(8)).astype(mx.bfloat16) / 65536
    expected = _reference(x[:rows], stock, bits)
    assert (abs(expected) > 0).all()
    record = (repack.record_pack(stock, bits),)
    y = repack.record_lane_many(x[:rows], record, (n,), bits, *route, "spread", "inline", columns)[0]
    assert _ulps(y, expected).max() <= 0.5


@nax_only
@pytest.mark.parametrize("sg,split", [(4, "contiguous"), (8, "interleave")])
@pytest.mark.parametrize("bits,group_size", [(2, 32), (3, 64), (5, 64), (6, 128)])
def test_repack_full_rows_match_dynamic_grouped_reader(bits, group_size, sg, split):
    widths = (64, 32)
    weights = [mx.random.normal((n, 512), key=mx.random.key(n)).astype(mx.bfloat16) for n in widths]
    tiles = tuple(repack.record_pack(mx.quantize(w, group_size=group_size, bits=bits), bits, group_size=group_size)
                  for w in weights)
    x = mx.random.normal((32, 512), key=mx.random.key(29)).astype(mx.bfloat16)
    for rows in (8, 16, 32):
        v = x[:rows]
        mr = min(rows, 16)
        with patch.object(repack, "_wide_kernel", wraps=repack._wide_kernel) as reader:
            actual = repack.record_lane_many(v, tiles, widths, bits, sg, split, "spread", "inline",
                                               group_size=group_size)
            assert reader.call_args.kwargs["full"] == (rows == 8 or rows == 16 and (bits <= 3 or split == "interleave"))
        dynamic = repack._wide_kernel(mr, widths, x.dtype, bits, sg, split, "spread", "inline", None,
                                               32, 512, group_size)
        prepared = matmul._lane_sums_launch(rows, 512, group_size, x.dtype)(inputs=[v])[0]
        expected = dynamic(inputs=[v, *tiles, prepared], grid=(32 * sg, 3, rows // mr), threadgroup=(32 * sg, 1, 1),
                           output_shapes=[(rows, n) for n in widths], output_dtypes=[x.dtype] * len(widths))
        assert all(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item() for a, b in zip(actual, expected, strict=True))


@nax_only
@pytest.mark.parametrize("bits", [2, 3, 5, 6])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_guarded_half_reader_matches_fp64(bits, group_size):
    k, n = 512, 64
    groups = k // group_size
    words = mx.random.randint(0, 1 << 31, (n, k * bits // 32), key=mx.random.key(bits)).astype(mx.uint32)
    coeff = mx.random.randint(1, 8, (n, groups), key=mx.random.key(17)).astype(mx.bfloat16)
    stock = words, coeff / 512, (coeff[:, ::-1] - 8) / 32
    x = mx.random.randint(-127, 128, (32, k), key=mx.random.key(84)).astype(mx.bfloat16) / 128
    record = repack.record_pack(stock, bits, group_size=group_size)
    for rows in (5, 16, 17, 32):
        expected = repack._fp64(x[:rows], stock, bits)
        actual, = repack.record_lane_many(x[:rows], (record,), (n,), bits, 8, "interleave", "half", "inline",
                                           group_size=group_size)
        assert _ulps(actual, expected).max() <= 0.5


@nax_only
@pytest.mark.parametrize("bits,group_size", [(2, 32), (3, 64), (3, 128), (5, 32), (5, 64), (5, 128), (6, 32), (6, 64), (6, 128)])
def test_lane_loaded_codes_repeat_the_staged_reader(bits, group_size):
    # The buffered reader still stages its codes, and folds the contiguous reader's groups in the same order.
    widths = (64, 32)
    keys = mx.random.split(mx.random.key(bits * group_size), 3)
    tiles = tuple(repack.record_pack(mx.quantize(mx.random.normal((n, 1024), key=key).astype(mx.bfloat16),
                                                  group_size=group_size, bits=bits), bits, group_size=group_size)
                  for n, key in zip(widths, keys))
    x = mx.random.normal((17, 1024), key=keys[2]).astype(mx.bfloat16)
    if group_size == 128:
        with patch.object(mx.fast, "metal_kernel", new=dict):
            for mr in (8, 16):
                kernel = repack._wide_kernel.__wrapped__(mr, widths, x.dtype, bits, 4, "contiguous",
                                                                "spread", "inline", None, 32, x.shape[-1], group_size)
                assert "matmul2d_descriptor(MR, NC, FK," in kernel["source"]
    # Sixteen columns a tile only where a column's group is whole words a lane pair, as the routes offer them.
    readers = [(32, "spread", "inline"), *[(16, "spread", False)] * (group_size * bits % 64 == 0),
               *[(32, "compensated", "inline")] * (bits > 4)]
    for m in (5, 16, 17):
        for columns, expand, guard in readers:
            lane, staged = (repack.record_lane_many(x[:m], tiles, widths, bits, 4, split, expand, guard, columns,
                                                     group_size=group_size) for split in ("contiguous", "buffered"))
            assert all(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item() for a, b in zip(lane, staged, strict=True))


@nax_only
@pytest.mark.parametrize("bits", [3, 5, 6])
def test_repack_grid_reader_combines_both_input_partitions(bits):
    k = 1024
    widths = (64, 32)
    stocks = [
        (mx.full((n, k * bits // 32), word, mx.uint32), mx.ones((n, k // 64), mx.bfloat16),
         mx.broadcast_to(mx.arange(n).astype(mx.bfloat16)[:, None], (n, k // 64)))
        for n, word in zip(widths, (0x13579BDF, 0x02468ACE), strict=True)
    ]
    tiles = tuple(repack.record_pack(source, bits) for source in stocks)
    cols = mx.arange(k)[None, :]
    rows = mx.arange(32)[:, None]
    # Partials need more bits than BF16 keeps, so rounding either before the sum changes the output.
    x = ((cols == rows) * 1.0078125 + (cols == 512 + 2 * rows) * 2.015625).astype(mx.bfloat16)
    route = (8, "grid", "spread", False, 32)
    assert route in repack._routes(k // 64, bits, 16)
    assert route not in repack._routes(k // 64, bits, 8)
    assert route not in repack._routes(k // 128, bits, 16)
    assert route in repack._routes(k // 32, bits, 16, 32) and route in repack._routes(k // 128, bits, 16, 128)
    assert route not in repack._routes(k // 64, bits, 16, 32) and route not in repack._routes(k // 256, bits, 16, 128)
    for m in (9, 15, 16, 17, 32):
        output = repack.record_lane_many(x[:m], tiles, widths, bits, *route)
        for y, source in zip(output, stocks, strict=True):
            expect = mx.array(repack._fp64(x[:m], source, bits), dtype=x.dtype)
            assert mx.array_equal(y.view(mx.uint16), expect.view(mx.uint16)).item()


@nax_only
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_staged_prefill_linear_grid(bits, dtype):
    x = mx.random.normal((129, 128), key=mx.random.key(19)).astype(dtype)
    w = mx.random.normal((320, 128), key=mx.random.key(29)).astype(x.dtype)
    stock = mx.quantize(w, group_size=64, bits=bits)
    launch = Mock(wraps=repack._repacked_staged_kernel(False))
    with patch.object(repack, "_repacked_staged_kernel", return_value=launch) as kernel:
        y = repack.repacked_staged_qmm(x, repack.record_pack(stock, bits), 64, bits, record=False)
    kernel.assert_called_once_with(False)
    assert launch.call_args.kwargs["grid"] == (128 * 5 * 3, 1, 1)
    native = lambda rows: mx.quantized_matmul(rows, *stock, transpose=True, group_size=64, bits=bits)
    assert repack._same_bits(y, native(x))
    batch = repack.repacked_batched_qmm(mx.concatenate((x, -x)), repack.record_pack(stock, bits), len(x), record=False, bits=bits)
    assert repack._same_bits(batch, mx.concatenate((native(x), native(-x))))


@nax_only
@pytest.mark.parametrize("packed,n,linear", [(True, 192, True), (True, 576, True), (False, 192, True), (False, 576, False)])
def test_int8_last_row_band(monkeypatch, packed, n, linear):
    x = mx.random.normal((321, 512), key=mx.random.key(17)).astype(mx.bfloat16)
    w = mx.random.normal((n, 512), key=mx.random.key(19)).astype(x.dtype)
    stock = mx.quantize(w, group_size=64, bits=4)
    expected = mx.concatenate([nax.int8_qmm(part, *stock, 4, fallback=False) for part in mx.split(x, [160])])
    if packed:
        tile = matmul.lane_pack(*stock, 64)
        run = lambda: repack._repacked_int8_qmm(x, tile, 64, 4, record=False, check_finite=True)
    else:
        run = lambda: nax._int8_qmm(x, *stock, 64, 4, nax._INT8_QMM_SIMDGROUPS[4], check_finite=True)
    kernels = nax._int8_qmm_kernels
    launch = Mock(wraps=kernels(packed, True)[1])
    monkeypatch.setattr(nax, "_int8_qmm_kernels", lambda packed=False, check_finite=False:
                        (None, launch) if check_finite else kernels(packed, check_finite))
    y, (_, valid) = run()
    assert launch.call_args.kwargs["grid"] == ((n * 11, 1, 1) if linear else (n, 11, 1))
    assert mx.array_equal(y, expected).item() and mx.all(valid).item()
    x[-1] = mx.nan
    _, (_, valid) = run()
    assert mx.all(valid[:-1]).item() and not mx.any(valid[-1]).item()


@nax_only
@pytest.mark.parametrize("bits", [2, 3, 5, 6])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_repack_record_codec_and_readers(bits, group_size):
    w = mx.random.normal((96, 512), key=mx.random.key(71)).astype(mx.bfloat16)
    x = mx.random.normal((37, 512), key=mx.random.key(29)).astype(w.dtype)
    stock = mx.quantize(w, group_size=group_size, bits=bits)
    record = repack.record_pack(stock, bits, group_size=group_size)
    assert record.nbytes == sum(a.nbytes for a in stock)
    restored = repack.record_unpack(record, *w.shape, w.dtype, bits, group_size=group_size)
    for original, copy in zip(stock, restored):
        assert mx.array_equal(original.view(mx.uint8), copy.view(mx.uint8)).item()
    def reference(inputs):
        return mx.quantized_matmul(inputs, *stock, transpose=True, group_size=group_size, bits=bits)
    assert mx.array_equal(repack.record_qmv(x[:1], record, w.shape[0], bits, group_size=group_size), reference(x[:1])).item()
    # Enough output tiles that stock takes its unsplit NAX matmul, with a half-filled last tile.
    wide = mx.quantize(mx.random.normal((544, 512), key=mx.random.key(83)).astype(w.dtype), group_size=group_size, bits=bits)
    wide_record = repack.record_pack(wide, bits, group_size=group_size)
    rows = mx.random.normal((1025, 512), key=mx.random.key(31)).astype(w.dtype)
    prefill = repack.record_prefill(rows, wide_record, 544, bits, group_size=group_size)
    assert mx.array_equal(prefill, mx.quantized_matmul(rows, *wide, transpose=True, group_size=group_size, bits=bits)).item()
    staged = repack.repacked_staged_qmm(rows, wide_record[:512], group_size, bits, record=False)
    int8 = repack.repacked_prefill_qmm("int8", group_size, bits=bits, record=False)(rows, wide_record[:512])
    fields = tuple(field[:512] for field in wide)
    native = mx.quantized_matmul(rows, *fields, transpose=True, group_size=group_size, bits=bits)
    assert mx.array_equal(staged, native).item()
    routed = repack.repacked_batched_qmm(mx.concatenate((rows, -rows)), wide_record[:512], len(rows),
                                         record=False, group_size=group_size, bits=bits)
    assert mx.array_equal(routed[:len(rows)], native).item()
    assert mx.array_equal(routed[len(rows):], mx.quantized_matmul(-rows, *fields, transpose=True, group_size=group_size, bits=bits)).item()
    assert mx.array_equal(int8, nax.int8_qmm(rows, *fields, bits)).item()
    assert mx.array_equal(repack.record_prefill(rows[:20], wide_record, 544, bits, group_size=group_size), prefill[:20]).item()
    other = mx.quantize(-w[32:], group_size=group_size, bits=bits)
    other_record = repack.record_pack(other, bits, group_size=group_size)
    refs = [repack._fp64(x[:16], source, bits) for source in (stock, other)]
    for width, split, guard in ((3, "interleave", "strict"), (16, "contiguous", "inline"), (16, "buffered", "inline")):
        inputs, reader = x[:width], ("compensated" if bits == 5 else "spread")
        outputs = repack.record_lane_many(inputs, (record, other_record), (96, 64), bits, 4, split, reader, guard,
                                          group_size=group_size)
        expected = refs
        if width == 3:
            outputs.append(repack.record_low(inputs, record, 96, bits, group_size=group_size))
            expected = [*refs, refs[0]]
        for output, ref in zip(outputs, expected, strict=True):
            assert _ulps(output, ref[:width]).max() <= 2


@nax_only
@pytest.mark.parametrize("bits", [3, 5, 6])
def test_repack_shortlist_scans_spans_and_refines_full_width(bits):
    if bits == 6:
        with patch.object(repack, "record_lane_many", wraps=repack.record_lane_many) as launch:
            repack.record_shortlist(mx.zeros((8, 128), mx.bfloat16), mx.zeros((8192, 26), mx.uint32), 8192, 6, None)
        assert launch.call_args.args[4:9] == (4, "interleave", "spread", False, 16)
    spans = [(64, 384), (512, 832)]
    scanned = np.concatenate([np.arange(lo, hi) for lo, hi in spans])
    wanted = [scanned[128:], scanned[:512]]
    weights = np.zeros((896, 512), dtype=np.float32)
    for row, ids in enumerate(wanted):
        weights[ids, row * 64 : (row + 1) * 64] = 1
    weights[384:512, :128] = 2
    weights[:, 256:] = -(weights[:, :64] + weights[:, 64:128]).mean(axis=1)[:, None]
    x = mx.array([[1] * 64 + [0] * 192 + [1] * 256, [0] * 64 + [1] * 64 + [0] * 128 + [1] * 256], mx.bfloat16)
    stock = mx.quantize(mx.array(weights, mx.bfloat16), group_size=64, bits=bits)
    ids, values = repack.record_shortlist(x, repack.record_pack(stock, bits), len(weights), bits, (spans, mx.array(scanned, mx.uint32)))
    expected = mx.quantized_matmul(x, *stock, transpose=True, group_size=64, bits=bits)
    np.testing.assert_array_equal(np.sort(np.array(ids), axis=1), wanted)
    assert mx.array_equal(values, mx.take_along_axis(expected, ids, axis=1)).item()


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_small_row_reader_matches_stock_qmv(bits, group_size):
    w = mx.random.normal((96, 1024), key=mx.random.key(87)).astype(mx.bfloat16)
    stock = mx.quantize(w, group_size=group_size, bits=bits)
    packed = matmul.lane_pack(*stock, group_size, bits=bits)
    x = mx.random.normal((8, 1024), key=mx.random.key(89)).astype(w.dtype)
    # Stock routes two or more rows to qmv_wide only from GPU generation 15.
    cases = [(1, 8, None), (1, 2, None)]
    if (nax._gpu_generation() or 0) >= 15:
        cases += [(3, 8, None), (7, 8, None), (8, 2, 3)]
    for m, nsg, ch in cases:
        ref = mx.quantized_matmul(x[:m], *stock, transpose=True, group_size=group_size, bits=bits)
        assert mx.array_equal(repack.small_rows(x[:m], packed, bits, nsg, ch, group_size=group_size), ref).item(), (m, nsg, ch)


def test_repacked_one_row_keeps_stock_cancellation_order(monkeypatch):
    x = mx.ones((1, 512), mx.bfloat16)
    codes, scales, biases = mx.zeros((64, 32), mx.uint32), mx.zeros((64, 8), x.dtype), mx.zeros((64, 8), x.dtype)
    biases[:32, mx.array([0, 2, 4])] = mx.array([2**25, 1, -(2**25)], x.dtype)
    biases[32:, mx.array([0, 4, 2])] = mx.array([2**25, 1, -(2**25)], x.dtype)
    tile = matmul.lane_pack(codes, scales, biases, 64, bits=2)
    expected = mx.quantized_matmul(x, codes, scales, biases, transpose=True, group_size=64, bits=2)
    assert mx.array_equal(repack.small_rows(x, tile, 2), expected).item()
    with pytest.raises(ValueError, match="input alignment"):
        repack.small_rows(x[:, :480], tile, 2)
    for bits, k, can_use in ((3, 256, False), (3, 512, True), (6, 256, True)):
        z = mx.zeros((1, k), dtype=mx.bfloat16)
        monkeypatch.setattr(repack, "_stock_one", lambda *_, z=z: z)
        monkeypatch.setattr(repack, "_project_one", lambda v, r, n, b, route, *a, z=z: z if route == repack._SMALL_ROWS else z + 1)
        assert repack._one_row(z, np.zeros(z.shape), (z,), None, 1, bits) == (repack._SMALL_ROWS if can_use else None)


@pytest.mark.parametrize("bits,k", [(2, 1536), (3, 1536), (5, 1536), (6, 768)])
@pytest.mark.parametrize("m", [2, 3, 4])
def test_repack_exact_rows_match_stock_row_qmv(monkeypatch, bits, k, m):
    ps = [_qlinear(k, 96, bits=bits, freeze=True) for _ in range(4)]
    x = mx.random.normal((1, m, k), key=mx.random.key(93)).astype(mx.bfloat16)
    sources = [tuple(p[name] for name in repack.STOCK_FIELDS) for p in ps[:2]]
    monkeypatch.setattr(inference, "_exact_verify_class", inference._exact_verify_class.__wrapped__)
    with repack._serving_verifier(None, ()) as verifier:
        expected = [verifier._linear(p, x) for p in ps]
        for winner, route in enumerate((("row_qmv_prepared",), ("row_qmv_inline",), repack._ROW_QMV), 1):
            for p, source in zip(ps[:2], sources, strict=True):
                w = repack.record_pack(source, bits)
                tile = repack.RepackedRecordLinear(w, x.dtype, bits=bits)
                vars(tile)["_repack_profile"] = repack.RepackProfile(route, route, route, route, exact=(route,) * 3)
                tile._adopt_target(p)
            with (patch.object(matmul, "qmv_rows", wraps=matmul.qmv_rows) as launched,
                  patch.object(inference, "_verify_projection_rows", wraps=inference._verify_projection_rows) as stock_group):
                assert all(repack._same_bits(y, ref) for y, ref in zip(verifier._linears(ps, x), expected, strict=True))
            inputs = [call.args[6] for call in launched.call_args_list if call.args[2] is None]
            assert (not inputs if route == repack._ROW_QMV else len(inputs) == 2 and inputs[0] is inputs[1]
                    and (inputs[0] is not None) == (winner == 1))
            stock_group.assert_called_once()
    w, stock, offered = repack.record_pack(sources[0], bits), lambda v: matmul.qmv_rows(v, *sources[0], 64, bits), repack.record_exact_rows_route
    for refused, route in enumerate((("row_qmv_prepared",), ("row_qmv_inline",), repack._ROW_QMV)):
        monkeypatch.setattr(repack, "record_exact_rows_route", lambda *a, r=refused: a[3] not in list(repack._EXACT_KINDS)[:r] and offered(*a))
        assert repack._exact_route(x[0], stock, w, 96, 96, bits) == route


def _setup_compact_head(monkeypatch, *, fast_verify=None, env=None, hold=None, capture=None, bits=3, k=512, via="pin"):
    if not nax.nax_available():
        pytest.skip("requires NAX")
    language, model = nn.Module(), nn.Module()
    model.language_model = language
    language.model = nn.Module()
    language.model.layers = []
    head = language.lm_head = _qlinear(k, 1024, bits=bits)
    model.eval()
    if capture is not None:
        capture.extend(np.array(head[name].view(mx.uint8)) for name in repack.STOCK_FIELDS)
    held = head.get(hold)
    route = (4, "contiguous", "spread", "inline", 32)
    profile = repack.RepackProfile((4, 1), (4, 1), route, route)
    if env is None:
        monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising=False)
    else:
        monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", env)
    monkeypatch.setenv("UNSLOTH_MLX_INT8_PREFILL", "0")
    monkeypatch.setattr(inference, "_lane_coverage", lambda *_: (None, None, [language], [head]))
    monkeypatch.setattr(repack, "_calibrate", lambda *_, **__: profile)
    monkeypatch.setattr(repack, "_calibrate_head", lambda *_, **__: True)
    monkeypatch.setattr(repack, "cached", lambda key, run, *args: run())
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    if via == "pin" and fast_verify is not None:
        inference.pin_fast_verify(model, fast_verify)
        vars(language).pop(inference._FAST_VERIFY_PIN, None)
    elif via == "warm":
        _stub_warm(monkeypatch, model)
        inference.warm_inference(model, fast_verify=fast_verify)
    return model, head, held


@pytest.mark.parametrize("bits,n,k,head,low,worth", [(3, 2048, 4096, False, 3, True), (3, 2048, 4095, False, 3, False),
    (5, 2048, 4096, False, 3, False), (6, 4096, 4096, False, 3, True), (4, 8192, 4095, False, 9, False),
    (8, 4096, 4096, False, 9, True), (8, 4095, 8192, False, 9, False), (4, 1 << 17, 4096, True, 9, True),
    (4, 1 << 17, 4096, True, 5, True), (4, 1 << 17, 4096, True, 3, False), (3, 1 << 17, 2048, True, 3, True)])
def test_lone_projections_pack_by_launch_width_input_depth_and_head_rows(bits, n, k, head, low, worth, monkeypatch):
    monkeypatch.setattr(repack, "_few_rows_ready", lambda: False)
    widths = repack.served_widths.set(tuple(range(low, low + 6)))
    assert repack._worth_alone(bits, n, k, head, bits in (4, 8)) is worth
    repack.served_widths.reset(widths)


def _pack_for_test(monkeypatch, tmp_path, projs, *, worth=None, ready=None):
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    root = nn.Module(); dict.update(root, {f"p{i}": p for i, p in enumerate(projs)}); root.eval()
    with monkeypatch.context() as mp:
        for obj, attr, val in ((repack, "_CACHE_PATH", tmp_path), (repack, "_READY", {}), (repack, "worth_repacking", worth), (repack, "_few_rows_ready", ready), (inference, "_lane_coverage", lambda *_: (None, None, [root], list(projs)))):
            if val is not None: mp.setattr(obj, attr, val)
        repack.repack_target(root)
    return root


def test_few_rows_selection_and_record_fallback(monkeypatch):
    for bits in (3, 4, 5, 6, 8):
        low = 4 if bits == 4 else 5
        assert all(repack.few_rows_supported(low, bits, gs, 512, 1024, nax_on=True) and repack.few_rows_supported(16, bits, gs, 512, 1024, nax_on=True)
                   and not repack.few_rows_supported(low - 1, bits, gs, 512, 1024, nax_on=True) and not repack.few_rows_supported(17, bits, gs, 512, 1024, nax_on=True) for gs in (32, 64, 128))
    assert repack.few_rows_supported(8, 5, 64, 256, 1024, nax_on=True) and repack._FEW_ROWS_PROBE_KEY in repack._route_config()
    assert not any(repack.few_rows_supported(*a[:5], nax_on=a[5]) for a in ((8, 2, 64, 512, 1024, True), (8, 4, 16, 512, 1024, True), (8, 4, 64, 224, 1024, True), (8, 4, 64, 528, 1024, True), (8, 4, 64, 512, 512, True), (8, 4, 64, 512, 1088, True), (8, 4, 64, 512, 1024, False)))
    seen, tried, prof = [], [], repack.RepackProfile(repack._ROW_QMV, repack._ROW_QMV, repack._FEW_ROWS, repack._FEW_ROWS, extra=tuple(m // 2 for m in range(17, 33)), exact=(repack._ROW_QMV,) * 3)
    for attr, fn in (("few_rows", lambda x, w, b, *, group_size=64: seen.append((x.shape[0], b, group_size)) or x), ("_wide_rows", lambda *a: tried.append(a[5]) or mx.zeros((17, 4), mx.bfloat16)), ("_ulps", lambda *a: np.zeros((17, 4))), ("_accurate", lambda *a: True)):
        monkeypatch.setattr(repack, attr, fn)
    repack.record_project(mx.zeros((8, 1024), mx.bfloat16), None, 512, 5, repack._FEW_ROWS, group_size=32)
    assert seen == [(8, 5, 32)] and repack._profile_few_widths(prof, 32) == set(range(5, 33)) and repack._wide_split(mx.zeros((17, 1024), mx.bfloat16), lambda v: v, None, np.zeros((17, 4)), 4, 5, prof) == 15 and 0 not in tried


@nax_only
def test_few_rows_reader_and_target_packing(monkeypatch, tmp_path):
    for bits, gs, dtype in ((3, 64, mx.bfloat16), (4, 32, mx.bfloat16), (4, 64, mx.float16), (4, 128, mx.bfloat16), (5, 64, mx.bfloat16), (6, 64, mx.bfloat16), (8, 64, mx.float16)):
        w = mx.quantize(mx.random.normal((512, 1024), key=mx.random.key(bits * 31 + gs)).astype(dtype), group_size=gs, bits=bits)
        tile, x = matmul.lane_pack(*w, gs, bits=bits), mx.random.normal((16, 1024), key=mx.random.key(7)).astype(dtype)
        shifted = mx.concatenate((mx.zeros((1,), dtype), x[:8].reshape(-1)))[1:].reshape(8, 1024)
        kernel = Mock(wraps=repack._few_rows_kernel())
        with patch.object(repack, "_few_rows_kernel", return_value=kernel):
            full = repack.few_rows(x, tile, bits, group_size=gs)
            assert dict(kernel.call_args.kwargs["template"])["FULL_ROWS"]
            assert repack._same_bits(repack.few_rows(x[:15], tile, bits, group_size=gs), full[:15])
            assert not dict(kernel.call_args.kwargs["template"])["FULL_ROWS"]
        assert all(repack._same_bits(repack.few_rows(x[:m], tile, bits, group_size=gs), mx.quantized_matmul(x[:m], *w, transpose=True, group_size=gs, bits=bits)) for m in (4 if bits == 4 else 6, 8, 16))
        assert repack._same_bits(repack.few_rows(shifted, tile, bits, group_size=gs), full[:8]) and repack._same_bits(repack.few_rows(x[:5], tile, bits, group_size=gs), full[:5])
    recs, tiles = [_qlinear(2048, 512, bits=b, freeze=True) for b in (5, 5, 2)], [_qlinear(2048, 512, bits=b, freeze=True) for b in (4, 4, 8)]
    x = mx.random.normal((1, 24, 2048), key=mx.random.key(23)).astype(mx.bfloat16)
    stock = {"r5": {m: recs[0](x[:, :m]) for m in (8, 16)}, "t4": {m: tiles[0](x[:, :m]) for m in (4, 8, 16)}, "t8": {m: tiles[2](x[:, :m]) for m in (8, 16)}}
    mx.eval(stock)
    root = _pack_for_test(monkeypatch, tmp_path, recs + tiles, worth=lambda *_: True)
    assert all(type(p) is repack.RepackedRecordLinear for p in recs) and vars(recs[2])["_repack_profile"].wide != repack._FEW_ROWS and all(type(p) is repack.RepackedLinear and vars(p).get("_repack_few_rows") for p in tiles)
    assert all(vars(p)["_repack_profile"].short == repack._FEW_ROWS and vars(p)["_repack_profile"].wide == repack._FEW_ROWS and vars(p)["_repack_profile"].extra == tuple(m // 2 for m in range(17, 33)) for p in recs[:2])
    few_seen, lane_seen, small_seen = [], [], []
    orig_few, orig_lane, orig_small, orig_gdn = repack.few_rows, matmul.lane_packed_qmms, repack.RepackedLinear._small_row_forward, matmul.joint_gdn_inputs
    for obj, attr, fn in ((repack, "few_rows", lambda v, w, b, *, group_size=64: few_seen.append((v.shape[0], b)) or orig_few(v, w, b, group_size=group_size)),
                          (matmul, "lane_packed_qmms", lambda v, ws, *a, **kw: lane_seen.append((v.shape[0], [w.shape[0] for w in ws])) or orig_lane(v, ws, *a, **kw)),
                          (repack.RepackedLinear, "_small_row_forward", lambda self, v, r: small_seen.append(r) or orig_small(self, v, r))):
        monkeypatch.setattr(obj, attr, fn)
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    try:
        y24 = recs[0](x)
        assert all(repack._same_bits(recs[0](x[:, :m]), stock["r5"][m]) for m in (8, 16)) and repack._same_bits(y24[:, :12], recs[0](x[:, :12])) and repack._same_bits(y24[:, 12:], recs[0](x[:, 12:]))
        b_p, a_p, k_s, v_s = (_qlinear(2048, n, bits=4, freeze=True) for n in (48, 48, 128, 128))
        for p in (k_s, v_s):
            repack.RepackedLinear(matmul.lane_pack(p.weight, p.scales, p.biases, 64, bits=4), mx.bfloat16, group_size=64, bits=4, _evaluated=True)._adopt_target(p)
        for p in (*tiles, b_p, a_p, k_s, v_s):
            p._unsloth_lane_qmm, p._unsloth_lane_verify_scopes = True, 1
        few_seen.clear()
        assert all(repack._same_bits(tiles[0](x[:, :m]), stock["t4"][m]) for m in (4, 8, 16)) and all(repack._same_bits(tiles[2](x[:, :m]), stock["t8"][m]) for m in (8, 16)) and few_seen == [(4, 4), (8, 4), (16, 4), (8, 8), (16, 8)] and not lane_seen and not small_seen
        verdicts, gdn_seen = {}, []
        vkey = lambda m, n: inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, m, n, 2048, 64, 4, mx.bfloat16, True)
        with monkeypatch.context() as mp:
            mp.setattr(inference, "_NAX_QMM_VERIFIED", verdicts)
            mp.setattr(matmul, "joint_gdn_inputs", lambda *a, **kw: gdn_seen.append(True) or orig_gdn(*a, **kw))
            assert inference._lane_projections((k_s, v_s, b_p, a_p), x[:, :16], bindings) == {}
            for p in (k_s, v_s, b_p, a_p): mx.eval(inference._lane_rows(p, x[:, :16], bindings, packed=isinstance(p, repack.RepackedLinear)))
            assert set(inference._lane_projections((k_s, v_s, b_p, a_p), x[:, :16], bindings)) == {0, 1, 2, 3} and gdn_seen == [True]
            gdn_seen.clear(); lane_seen.clear(); verdicts[vkey(16, 512)] = verdicts[vkey(8, 128)] = True
            assert set(inference._lane_projections((tiles[0], tiles[1], b_p, a_p), x[:, :16], bindings)) == {2, 3} and not gdn_seen
            assert set(inference._lane_projections((tiles[0], k_s, v_s), x[:, :8], bindings)) == {1, 2} and lane_seen == [(8, [128, 128])]
            assert repack._same_bits(tiles[0](x[:, :8]), tiles[0](x[:, :8])) and repack._same_bits(tiles[0](x[:, :8]), stock["t4"][8])
        repack._restore(k_s), repack._restore(v_s), few_seen.clear(), lane_seen.clear(), mx.eval(tiles[0](x))
        assert not few_seen and (24, [512]) in lane_seen
        with monkeypatch.context() as mp: mp.setitem(vars(tiles[0]), "_unsloth_singleton_scopes", 1); mx.eval(tiles[0](x[:, :8]))
        with inference.native_lane_projections(): mx.eval(tiles[0](x[:, :8]))
        assert not few_seen
    finally: repack.restore_model(root)
    orig_check, orig_enq = repack._few_rows_check_exprs, repack._RepackBatch.enqueue
    for fail_batch in (False, True):
        pair = [_qlinear(1024, 512, bits=b, freeze=True) for b in ((5, 5, 4, 4) if fail_batch else (5, 4))]
        kept, enq = {}, []
        def check(s, p, b, *a):
            if fail_batch and kept.setdefault(b, id(s[0])) == id(s[0]): return orig_check(s, p, b, *a)
            return [mx.array(False)]
        with monkeypatch.context() as mp:
            mp.setattr(repack, "_few_rows_check_exprs", check)
            mp.setattr(repack._RepackBatch, "enqueue", lambda self, pl, **kw: enq.append(len(pl)) or orig_enq(self, pl, **kw))
            fb_root = _pack_for_test(monkeypatch, tmp_path / f"fb{int(fail_batch)}", pair, worth=lambda *_: True)
        try:
            assert all(type(p) is (repack.RepackedRecordLinear if p.bits == 5 else repack.RepackedLinear) for p in pair)
            assert [vars(p)["_repack_profile"].wide == repack._FEW_ROWS for p in pair if p.bits == 5].count(True) == int(fail_batch)
            assert [bool(vars(p).get("_repack_few_rows")) for p in pair if p.bits == 4].count(True) == int(fail_batch) and (not fail_batch or len(enq) >= 2)
        finally: repack.restore_model(fb_root)
    assert all("_repack_few_rows" not in vars(p) for p in tiles)


@nax_only
def test_narrow_kv_projections_pack_and_preserve_decode_prefill_and_restore(monkeypatch, tmp_path):
    specs = (("k4", 4, 256), ("k5", 5, 256), ("w4", 4, 2048), ("w5", 5, 2048), ("narrow", 5, 128))
    projs = {name: _qlinear(4096, n, bits=bits, freeze=True) for name, bits, n in specs}
    xs = {m: mx.random.normal((1, m, 4096), key=mx.random.key(60 + m)).astype(mx.bfloat16) for m in (1, 4, 16, 64, 71, 73)}
    stock = {(k, m): projs[k](xs[m]) for k in ("k4", "k5", "w4", "w5") for m in (1, 4, 64, 71, 73)}
    ref16 = {name: mx.quantized_matmul(xs[16][0], *(mx.concatenate([projs[name][f]] * 2, axis=0) for f in repack.STOCK_FIELDS), transpose=True, group_size=64, bits=bits)[:, :n][None] for name, bits, n in specs[:2]}
    mx.eval(stock, ref16)
    root = _pack_for_test(monkeypatch, tmp_path, projs.values())
    assert type(projs["narrow"]) is nn.QuantizedLinear and all(type(projs[k]) is repack.RepackedLinear and vars(projs[k]).get("_repack_few_rows") for k in ("k4", "w4")) and all(type(projs[k]) is repack.RepackedRecordLinear and vars(projs[k])["_repack_profile"].wide == repack._FEW_ROWS for k in ("k5", "w5"))
    for k in ("k4", "w4"):
        projs[k]._unsloth_lane_qmm, projs[k]._unsloth_lane_verify_scopes = True, 1
    try:
        for flag in (0, 1):
            with mx.config.scoped_update(MLX_ENABLE_INT8_QMM=flag):
                assert repack._same_bits(projs["k4"](xs[4]), stock[("k4", 4)]), flag
        mx.eval(projs["k4"](xs[64]), projs["k5"](xs[64]))
        templates, orig_kernel = [], repack._sliced_qmm_kernel
        with monkeypatch.context() as mp, patch.object(repack.RepackedAffineProjection, "borrow", side_effect=AssertionError("unpacked")), patch.object(matmul, "lane_unpack", side_effect=AssertionError("unpacked")):
            mp.setattr(repack, "_sliced_qmm_kernel", lambda kind: (lambda fn: (lambda *a, **kw: (templates.append((kind, tuple(kw["template"]))), fn(*a, **kw))[1]))(orig_kernel(kind)))
            for k in ("k4", "k5"):
                templates.clear()
                assert repack._same_bits(projs[k](xs[1]), stock[(k, 1)]) and repack._same_bits(projs[k](xs[16]), ref16[k]) and repack._same_bits(projs[k](xs[71]), stock[(k, 71)]) and repack._same_bits(projs[k](xs[73]), stock[(k, 73)])
                assert len(templates) == 2 and templates[0] == templates[1] and not any(t[0] in ("M", "PARTS") for t in templates[0][1])
            with mx.config.scoped_update(MLX_METAL_RUNTIME_COMPILE=0):
                for k in ("w4", "w5"):
                    assert all(repack._same_bits(projs[k](xs[m]), stock[(k, m)]) for m in (64, 71, 73))
        with monkeypatch.context() as mp:
            x_wide = mx.tile(xs[64], (1, 5, 1))[:, :257]
            mp.setattr(repack, "sliced_qmm", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("sliced_qmm")))
            mx.eval(projs["w4"](x_wide), projs["w5"](x_wide))
            mp.setattr(repack, "_REPACKED_QMM_VERIFIED", {(256, 4096, 64, mx.bfloat16, 4): False, (256, 4096, 64, mx.bfloat16, 5): False, (2048, 4096, 64, mx.bfloat16, 4): False})
            assert repack._same_bits(projs["k4"](xs[64]), stock[("k4", 64)]) and mx.eval(projs["k5"](xs[64]), projs["w4"](xs[64])) is None
            mp.setattr(repack, "_REPACKED_QMM_VERIFIED", {})
            mp.setattr(repack, "_REPACKED_STAGED_VERIFIED", {(64, 256, 4096, 64, 4, mx.bfloat16): False})
            assert repack._same_bits(projs["k4"](xs[64]), stock[("k4", 64)])
        for idx, (dt, bits, gs, n_out, k_in, rows) in enumerate(((mx.bfloat16, 4, 64, 4096, 6656, 109), (mx.float16, 4, 32, 4096, 6656, 88), (mx.bfloat16, 5, 128, 4096, 6656, 109), (mx.bfloat16, 8, 64, 8192, 6656, 33), (mx.bfloat16, 4, 64, 256, 2048, 2048))):
            p = _qlinear(k_in, n_out, bits=bits, group_size=gs, dtype=dt, freeze=True)
            xm = mx.random.normal((1, rows, k_in), key=mx.random.key(90 + idx)).astype(dt)
            want = p(xm); mx.eval(want)
            r2 = _pack_for_test(monkeypatch, tmp_path / f"mid{idx}", [p], worth=lambda *_: True)
            try:
                with mx.config.scoped_update(MLX_METAL_RUNTIME_COMPILE=0), patch.object(repack.RepackedAffineProjection, "borrow", side_effect=AssertionError("unpacked")):
                    assert repack._same_bits(p(xm), want)
            finally:
                repack.restore_model(r2)
        with monkeypatch.context() as mp:
            verdicts, borrows, orig_borrow = {}, [], repack.RepackedAffineProjection.borrow
            mp.setattr(repack, "_REPACKED_QMM_VERIFIED", verdicts)
            mp.setattr(repack.RepackedAffineProjection, "borrow", lambda self, *a: borrows.append(1) or orig_borrow(self, *a))
            x_unsplit = mx.tile(xs[64], (1, 33, 1))
            mx.eval(projs["k4"](xs[64]), projs["k4"](xs[71]))
            assert len(borrows) == 1 and repack._same_bits(projs["k4"](x_unsplit), mx.quantized_matmul(x_unsplit, *orig_borrow(projs["k4"]), transpose=True, group_size=64, bits=4)) and len(borrows) == 2
            mx.eval(projs["k4"](x_unsplit))
            assert len(borrows) == 2 and len(verdicts) == 2
        q_w, k_n, v_n, k128, v128 = (_qlinear(4096, n, bits=b, freeze=True) for b, n in ((4, 2048), (5, 256), (5, 256), (5, 128), (5, 128)))
        assert repack._group_worth(((q_w, k_n, v_n),), {id(q_w), id(k_n), id(v_n)}) and not repack._group_worth(((q_w, k128, v128),), {id(q_w), id(k128), id(v128)})
    finally:
        repack.restore_model(root)
    assert all(type(p) is nn.QuantizedLinear for p in projs.values()) and repack._same_bits(projs["k4"](xs[64]), stock[("k4", 64)])


@nax_only
@pytest.mark.parametrize("dtype,bits,gs", [(mx.bfloat16, 4, 64), (mx.float16, 4, 32), (mx.bfloat16, 5, 128), (mx.bfloat16, 8, 64)])
def test_repacked_swiglu_up_matches_stock_and_differentiates(monkeypatch, tmp_path, dtype, bits, gs):
    from mlx_vlm.models.muse_glimmer.language import MLP
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    mlp = MLP(TextConfig(hidden_size=2048, intermediate_size=2048))
    mlp.set_dtype(dtype)
    nn.quantize(mlp, group_size=gs, bits=bits)
    mlp.eval().freeze()
    x = (mx.random.normal((1, 257, 2048), key=mx.random.key(bits + gs)) * 1.5).astype(dtype)
    c = mx.random.normal((1, 257, 2048), key=mx.random.key(9)).astype(dtype)
    want = mlp(x)
    want_dx = mx.grad(lambda v: (mlp(v) * c).astype(mx.float32).sum())(x)
    want_jvp = mx.jvp(mlp, [x], [c])[1][0]
    mx.eval(want, want_dx, want_jvp)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    root = nn.Module(); root.mlp = mlp; root.eval()
    projs = [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
    with monkeypatch.context() as mp:
        mp.setattr(repack, "_CACHE_PATH", tmp_path)
        mp.setattr(repack, "_READY", {})
        mp.setattr(repack, "worth_repacking", lambda *_: True)
        mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [root], projs))
        repack.repack_target(root)
    assert all(isinstance(p, repack.RepackedLinear) for p in projs)
    try:
        with inference.dense_prefill_linear(root):
            with mx.config.scoped_update(MLX_METAL_RUNTIME_COMPILE=0), patch.object(
                    repack.RepackedAffineProjection, "borrow", side_effect=AssertionError("unpacked")):
                got = mlp(x)
                mx.eval(got)
            assert repack._same_bits(got, want)
            with patch.object(repack, "repacked_staged_qmm", wraps=repack.repacked_staged_qmm) as qmm:
                assert repack._same_bits(mlp(x), want) and [ca.kwargs.get("gate") is not None for ca in qmm.call_args_list] == [False, True, False]
            assert repack._same_bits(mx.grad(lambda v: (mlp(v) * c).astype(mx.float32).sum())(x), want_dx)
            assert repack._same_bits(mx.jvp(mlp, [x], [c])[1][0], want_jvp)
            bias = mx.linspace(-0.5, 0.5, 2048).astype(dtype)
            dict.__setitem__(mlp.up_proj, "bias", bias)
            try:
                gate = mlp.gate_proj(x)
                up_raw = mx.quantized_matmul(x, *mlp.up_proj.borrow(), transpose=True, group_size=gs, bits=bits) + bias
                assert repack._same_bits(mlp(x), mlp.down_proj(nn.silu(gate) * up_raw))
            finally:
                dict.__delitem__(mlp.up_proj, "bias")
        with monkeypatch.context() as mp:
            free, native = [], inference._lane_block_native
            def probe():
                if (got := inference._DENSE_QMM_LOCK.acquire(blocking=False)):
                    inference._DENSE_QMM_LOCK.release()
                free.append(got)
            def watched(module):
                thread = Thread(target=probe); thread.start(); thread.join()
                return native(module)
            mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [root], projs))
            with inference.dense_prefill_linear(root):
                mp.setattr(inference, "_lane_block_native", watched)
                with inference.row_invariant_lane_projections(root):
                    entered = len(free)
                assert 0 < entered < len(free) and not any(free) and repack._same_bits(mlp(x), want)
            assert "_unsloth_lane_block" not in vars(mlp) and type(mlp) is MLP
    finally:
        repack.restore_model(root)
    assert type(mlp) is MLP and all(type(p) is nn.QuantizedLinear for p in projs)


def test_sum_parts_scalar_zero_avoids_zeros_like_and_preserves_bits():
    for dt in (mx.bfloat16, mx.float16):
        x = mx.zeros((17, 32), dt)
        for s in (2, 3, 4):
            parts = mx.random.normal((s, 17, 32), key=mx.random.key(s)).astype(mx.float32)
            parts = mx.where(parts > 1.5, mx.array(-0.0, mx.float32), parts)
            want = mx.zeros_like(parts[0])
            for term in parts:
                want = want + term
            want = want.astype(dt)
            with patch.object(mx, "zeros_like", side_effect=AssertionError("zeros_like")):
                got = repack._sum_parts(parts, x)
            assert repack._same_bits(got, want)


def test_repack_prefill_preparation_samples_past_the_batched_heights(monkeypatch):
    for bias in (True, False):
        p = _qlinear(1536, 512, bits=3, bias=bias, freeze=True)
        assert (repack._stock_operand(p) is None) == bias
    source = tuple(p[name] for name in repack.STOCK_FIELDS)
    profile = repack.RepackProfile(*[repack._ROW_QMV] * 4)
    monkeypatch.setattr(repack, "prepare_record", lambda source, bits, **_: (repack._convert(source, bits), profile))
    heights = []
    monkeypatch.setattr(repack, "prefill_prepare", lambda module, x, stock: heights.append(x.shape[0]))
    assert repack._install_record(p, source, 512, 24, mx.bfloat16, False) is not None
    assert heights and heights[0] > max(repack._BATCH_QMM_ROWS)


@pytest.mark.parametrize("via,bits,corrupt", [
    ("warm", 2, None), ("pin", 3, None), ("pin", 3, "layout"), ("pin", 3, "arithmetic"),
])
def test_repack_setup_repacks_with_int8_prefill(monkeypatch, via, bits, corrupt):
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    if corrupt == "layout":
        kernel = nax.int8_qmm
        monkeypatch.setattr(nax, "int8_qmm", lambda *args, **kwargs: kernel(*args, **kwargs) + 1)
    elif corrupt == "arithmetic":
        kernel = nax._int8_qmm
        def bad_result(*args, **kwargs):
            y, flags = kernel(*args, **kwargs)
            return y + 1, flags
        monkeypatch.setattr(nax, "_int8_qmm", bad_result)
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=True, env=None, bits=bits, k=1024, via=via)
    assert repack.read_record(head) is not None and set(head.parameters()) == {"repacked"}
    with inference.nax_quantized_linear(model, int8_prefill=True):
        assert (inference.prefill_route(head, 37) == "int8") == (corrupt is None)
        if not corrupt:
            x = mx.random.normal((37, 1024), key=mx.random.key(12)).astype(mx.bfloat16)
            expected = repack.repacked_prefill_qmm("int8", 64, record=False, bits=bits)(x, head.repacked)
            with patch.object(matmul, "lane_unpack", side_effect=AssertionError("borrowed a stock weight")):
                assert repack._same_bits(head(x), expected)


def test_repacked_int8_prefill_declines_one_token_forwards(monkeypatch):
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=True, env=None, bits=3, k=1024)
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    x = mx.random.normal((32, 1, 1024), key=mx.random.key(3)).astype(mx.bfloat16)
    launches, kernel = [], nax._int8_qmm
    monkeypatch.setattr(nax, "_int8_qmm", lambda *a, **kw: launches.append(a[0].shape[0]) or kernel(*a, **kw))
    with inference.nax_quantized_linear(model, int8_prefill=True):
        assert inference.prefill_route(head, 32) == "int8"
        with inference.forward_tokens(1):
            with inference.forward_tokens(32):
                mx.eval(head(x))
                assert launches
            launches.clear()
            mx.eval(head(x))
            assert not launches


@pytest.mark.parametrize("enabled,env,expected,via", [
    (True, "0", True, "pin"), (None, "1", True, "pin"), (False, "1", False, "pin"), (None, "0", False, "pin"),
    (None, None, False, "pin"), (True, "0", True, "warm"), (None, "1", True, "warm"), (False, "1", False, "warm"),
])
def test_repack_setup_decision(monkeypatch, enabled, env, expected, via):
    original_bytes = []
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=None, env=env, capture=original_bytes, via="none")
    assert repack.read_record(head) is None
    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [])
    if env is None:
        assert not inference.fast_verify_requested(model)
        monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
        assert inference.fast_verify_requested(model)
        monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY")
    if via == "warm":
        _stub_warm(monkeypatch, model)
        inference.warm_inference(model, fast_verify=enabled)
    else:
        assert inference.pin_fast_verify(model, enabled) is expected
        if not expected:
            vars(model.language_model).pop(inference._FAST_VERIFY_PIN)
    original = repack.read_record(head)
    assert (original is not None) is expected
    for traits in ((), ("speculative",)):
        with inference.inference_scopes(model, traits, fast_verify=True):
            assert repack.read_record(head) == original
        assert repack.read_record(head) == original
    if not expected:
        assert set(head.parameters()) == set(repack.STOCK_FIELDS)
        for name, value in zip(repack.STOCK_FIELDS, original_bytes, strict=True):
            assert np.array_equal(head[name].view(mx.uint8), value)


def test_false_pin_outlives_release_under_fast_verify_env(monkeypatch):
    import inspect
    params = inspect.signature(loader.FastMLXModel.from_pretrained).parameters
    assert "fast_verify" not in params and "int8_prefill" not in params
    assert not hasattr(loader, "_pack_fast_verify_load")
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising=False)
    passive = nn.Module().eval()
    assert not inference.pin_fast_verify(passive)
    inference._fast_verify_state(passive).pop(inference._FAST_VERIFY_PIN)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    assert inference._fast_verify_decision(passive)
    true_pinned = nn.Module().eval()
    assert inference.pin_fast_verify(true_pinned, True)
    inference._fast_verify_state(true_pinned).pop(inference._FAST_VERIFY_PIN)
    assert not repack.holds_repacked(true_pinned)
    assert inference._fast_verify_decision(true_pinned)
    model = nn.Module().eval()
    model.generate = lambda *a, **kw: None
    assert inference._fast_verify_decision(model)
    assert not inference.pin_fast_verify(model, False)
    inference._fast_verify_state(model).pop(inference._FAST_VERIFY_PIN)
    assert not inference._fast_verify_decision(model)
    assert not inference.fast_verify_requested(model)
    repacked = []
    monkeypatch.setattr(repack, "repack_target", lambda target: repacked.append(target))
    _stub_warm(monkeypatch, model)
    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [])
    with inference.inference_scopes(model, (), fast_verify=True):
        assert inference._fast_verify_held(model)
    inference.warm_inference(model)
    assert repacked == []
    inference.warm_inference(model, fast_verify=True)
    assert repacked == [model]
    repacked.clear()
    assert not inference.pin_fast_verify(model)
    assert repacked == []
    monkeypatch.setattr(speculative, "_build_pinned", lambda *a: type("D", (), {})()); held, owned = nn.Module().eval(), nn.Module().eval()
    inference.pin_fast_verify(held, True); speculative._built(None, None, held); speculative._built(None, None, owned, fast_verify=True)
    late = speculative._built(None, None, (later := nn.Module().eval()), fast_verify=True); inference.pin_fast_verify(later, True); del late
    assert inference._fast_verify_state(held)[inference._FAST_VERIFY_PIN] and inference._fast_verify_state(later)[inference._FAST_VERIFY_PIN] and inference._FAST_VERIFY_PIN not in inference._fast_verify_state(owned)
    with patch.object(repack, "restore_model", side_effect=KeyError("restored")), pytest.raises(KeyError, match="restored"): utils.save_merged_model(model, None, "unused")


def test_pin_repack_preserves_open_dense_scope(monkeypatch):
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=None, env=None, via="none")
    x = mx.random.normal((2, 1, 512), key=mx.random.key(17)).astype(mx.bfloat16)
    with inference.dense_prefill_linear(model), inference.singleton_quantized_decode(model):
        assert type(head) is not nn.QuantizedLinear
        assert inference.pin_fast_verify(model, True)
        assert model.language_model.lm_head is head and repack.read_record(head) is not None
        assert vars(head)["_unsloth_dense_qmm_scopes"] == 1
        assert vars(head)["_unsloth_singleton_scopes"] == 1
        expected = mx.concatenate([head(x[i:i + 1]) for i in range(len(x))], axis=0)
        with patch.object(repack, "record_project_rows", wraps=repack.record_project_rows) as project:
            assert repack._same_bits(head(x), expected)
        assert [call.args[0].shape for call in project.call_args_list] == [(1, 512)] * len(x)
    assert model.language_model.lm_head is head and repack.read_record(head) is not None
    assert "_unsloth_dense_qmm_scopes" not in vars(head)
    assert "_unsloth_singleton_scopes" not in vars(head)


@pytest.mark.parametrize("via", ["warm", "pin"])
def test_pinning_off_retires_repacked_target_without_repacking(monkeypatch, via):
    original = []
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=None, env="0", capture=original, via="none")
    state = vars(model.language_model)
    if via == "pin":
        for refuse in (True, False):  # a pack that installs nothing keeps no decision
            state.pop("_unsloth_repack_done", None)
            with monkeypatch.context() as m:
                if refuse:
                    m.setattr(repack, "_repack_one", lambda *_, **__: None)
                assert inference.pin_fast_verify(model, True)
            state.pop(inference._FAST_VERIFY_PIN)
            assert inference.fast_verify_requested(model) is not refuse
    else:
        _stub_warm(monkeypatch, model)
        inference.warm_inference(model, fast_verify=True)
    assert repack.read_record(head) is not None and inference.fast_verify_requested(model)
    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [])
    with pytest.raises(ValueError, match="pin_fast_verify"), inference.inference_scopes(model, (), fast_verify=False):
        pass
    if via == "pin":  # any restore drops a decision only the packed layouts held
        repack.restore_model(model)
        assert type(head) is nn.QuantizedLinear and not inference.fast_verify_requested(model)
    assert not inference.pin_fast_verify(model, False)
    assert type(head) is nn.QuantizedLinear and repack.read_record(head) is None
    assert all(np.array_equal(head[name].view(mx.uint8), data) for name, data in zip(repack.STOCK_FIELDS, original, strict=True))
    vars(model.language_model).pop(inference._FAST_VERIFY_PIN)
    assert not inference.fast_verify_requested(model)   # retired packing keeps no decision
    with inference.inference_scopes(model, (), fast_verify=False):
        assert not inference._fast_verify_held(model)
    assert inference.pin_fast_verify(model, True) and repack.read_record(head) is None


@pytest.mark.parametrize("changed,width,spans", [(0, 1, True), (1, matmul.LANE_QMM_MAX_ROWS, False)])
def test_cached_head_checks_candidate_ids_and_scores_on_new_weights(monkeypatch, changed, width, spans):
    monkeypatch.setattr(repack, "prepare_record", lambda source, bits, **_: (repack.record_pack(source, bits), None))
    monkeypatch.setattr(inference, "_sparse_head_shape", lambda _: (1024, 512, mx.bfloat16))
    def shortlist(head, x, shape, scan):
        value = [mx.zeros((len(x), 2), mx.uint32), mx.zeros((len(x), 2), mx.float32)]
        if (len(x) == width and (scan is not None) == spans and isinstance(head, repack.RepackedRecordLinear)
                and head.borrow(("biases",))[0][0, 0].item() < 0):
            value[changed] += 1
        return tuple(value)
    monkeypatch.setattr(inference, "_sparse_head_candidates", shortlist)
    for shift in (1, -1):
        source = mx.quantize(mx.full((1024, 512), shift, mx.bfloat16), group_size=64, bits=3)
        (head := nn.QuantizedLinear(512, 1024, bias=False, bits=3)).update(dict(zip(repack.STOCK_FIELDS, source)))
        assert (repack._install_record(head, source, 1024, 8, mx.bfloat16, True) is not None) == (shift == 1)


def test_repack_setup_uses_one_head_and_repacked_boundaries(monkeypatch, caplog):
    for field in repack.STOCK_FIELDS:
        _, refused, held = _setup_compact_head(monkeypatch, fast_verify=True, env="0", hold=field)
        assert repack.read_record(refused) is None and refused[field] is held
    original_bytes = []
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=True, env="0", capture=original_bytes)
    draft = nn.Module()
    draft.lm_head = head
    snapshot = repack.read_record(head)
    monkeypatch.setattr(nax, "_INT8_PREFILL_MIN_K", 512)
    for _ in range(2):
        with inference.nax_quantized_linear(model, int8_prefill=True):
            assert repack.read_record(head) == snapshot
    assert "Int8 Prefill skips compact affine weights" not in caplog.text
    x = mx.random.normal((3, 8, 512), key=mx.random.key(5)).astype(mx.bfloat16)
    original = tuple(mx.array(value).view(dtype) for value, dtype in
                     zip(original_bytes, (mx.uint32, mx.bfloat16, mx.bfloat16), strict=True))
    assert _ulps(draft.lm_head(x), _reference(x.reshape(-1, 512), original, 3).reshape(3, 8, -1)).max() <= 2
    shortlist = speculative._ShortlistHead.of(model.language_model)
    shortlist.prepare()
    stock = nn.QuantizedLinear(512, 1024, bias=False, bits=3)
    stock.update(dict(zip(repack.STOCK_FIELDS, original)))
    stock.eval()
    ids, scores = inference._sparse_head_candidates(stock, x, snapshot.shape)
    expected = mx.take_along_axis(ids, mx.argmax(scores, axis=-1, keepdims=True), axis=-1)
    assert shortlist._scan is None and mx.array_equal(shortlist(x), expected.reshape(3, 8)).item()
    model.set_dtype(mx.float16, predicate=lambda _: False)
    assert repack.read_record(head).weight is snapshot.weight
    for duplicate in (copy, deepcopy):
        clone = duplicate(head)
        assert type(clone) is nn.QuantizedLinear
        assert set(clone.parameters()) == set(repack.STOCK_FIELDS)
        assert all(np.array_equal(clone[name].view(mx.uint8), value)
                   for name, value in zip(repack.STOCK_FIELDS, original_bytes, strict=True))
        assert repack.read_record(head).weight is snapshot.weight
    mlp = nn.Module()
    mlp.gate_proj = mlp.up_proj = mlp.down_proj = head
    captured = ane._sources(mlp)
    sources = tuple(ane._weak_source(*source) for source in captured)
    bank = SimpleNamespace(sources=[sources], users=0, program=SimpleNamespace(request=lambda *_: None))
    split = ane._Split(mlp, 32, 64, SimpleNamespace(input=None, output=None), bank)
    assert split.hidden == snapshot.shape[0]
    assert ane._rerouted(ane._route(mlp, 64), "stock/stock/stock")
    remainder = split.rest[0]
    inputs = mx.broadcast_to(x[0, :1], (33, 512))
    remainder_before_cast = remainder(inputs, snapshot.weight)
    assert mx.allclose(remainder_before_cast, stock(inputs)[:, 32:], rtol=0.01, atol=0.002).item()
    model.set_dtype(mx.float16, predicate=lambda dtype: dtype == mx.bfloat16)
    assert head.scales.dtype == mx.float16 and head.weight.dtype == mx.uint32
    expected = mx.dequantize(*original, group_size=64, bits=3).astype(mx.float32)
    assert mx.array_equal(ane._dequantized(captured[0]), expected).item()
    assert mx.array_equal(remainder(inputs, snapshot.weight), remainder_before_cast).item()
    head.set_dtype(mx.bfloat16)
    repack.repack_target(model)
    assert head is draft.lm_head and type(head) is nn.QuantizedLinear
    assert all(mx.array_equal(head[name], value.astype(head[name].dtype)).item()
               for name, value in zip(repack.STOCK_FIELDS, original))


@nax_only
@pytest.mark.parametrize("bits", [3, 4])
def test_repacked_batched_verify_uses_sequence_width(monkeypatch, bits):
    if bits == 3:
        _, projection, _ = _setup_compact_head(monkeypatch, fast_verify=True, env="0")
    else:
        fields = mx.quantize(mx.random.normal((128, 512), key=mx.random.key(13)).astype(mx.bfloat16),
                             group_size=64, bits=4)
        projection = repack.RepackedLinear(matmul.lane_pack(*fields, 64), mx.bfloat16)
        projection._unsloth_lane_qmm = True
        vars(projection)["_unsloth_lane_qmm_ready"] = {
            shape: (32, projection._lane_signature(mx.bfloat16)) for shape in ((32, 512), (1, 32, 512))
        }
    x = mx.random.normal((8, 8, 512), key=mx.random.key(19)).astype(mx.bfloat16)
    monkeypatch.setattr(inference._VERIFY_STATE, "lane", True, raising=False)
    chunks = [x.reshape(2, 32, 512)[i:i + 1] for i in range(2)]
    expected = mx.concatenate([inference._verify_lane(projection, part, ()) for part in chunks], axis=1)
    got = inference._verify_lane(projection, x, ())
    assert mx.array_equal(got, expected.reshape(*x.shape[:-1], -1)).item()
    long = x.reshape(1, 64, 512)
    prefill = inference._verify_lane(projection, long, ())
    if bits == 3:
        record = repack.read_record(projection)
        expected = repack.record_prefill(long[0], record.weight, record.shape[0], bits)
        assert mx.array_equal(prefill[0], expected).item()
    else:
        assert prefill is None


def test_native_checkpoints_restore_stock_layouts(monkeypatch, tmp_path):
    original = []
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=True, env="0", capture=original)
    assert repack.read_record(head) is not None
    path = str(tmp_path / "model.safetensors")
    model.save_weights(path)
    assert type(head) is nn.QuantizedLinear
    saved = mx.load(path)
    assert {k for k in saved if k.startswith("language_model.lm_head.")} == {
        f"language_model.lm_head.{name}" for name in repack.STOCK_FIELDS}
    for name, data in zip(repack.STOCK_FIELDS, original, strict=True):
        assert np.array_equal(np.array(saved[f"language_model.lm_head.{name}"].view(mx.uint8)), data)
    fresh, fresh_head, _ = _setup_compact_head(monkeypatch, fast_verify=True, env="0")
    assert repack.read_record(fresh_head) is not None
    fresh.load_weights(path)
    assert type(fresh_head) is nn.QuantizedLinear
    for name, data in zip(repack.STOCK_FIELDS, original, strict=True):
        assert np.array_equal(np.array(fresh_head[name].view(mx.uint8)), data)


def _pack_from_another_thread(model):
    def warm_up():
        if repack.conversion_lock.acquire(blocking=False):
            try:
                inference.pin_fast_verify(model, True)
            finally:
                repack.conversion_lock.release()

    mx.eval(model.parameters())
    with ThreadPoolExecutor(1) as pool:
        pool.submit(warm_up).result()


@nax_only
def test_a_projection_packed_on_another_thread_serves_this_one(monkeypatch):
    x = mx.random.normal((1, 512), key=mx.random.key(3)).astype(mx.bfloat16)
    for _ in range(2):
        model, head, _ = _setup_compact_head(monkeypatch, via="none")
        _pack_from_another_thread(model)
        assert repack.read_record(head) is not None
        mx.eval(head(x))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_tile_published_on_another_thread_is_evaluated(dtype):
    p = nn.QuantizedLinear(512, 64, bias=False, bits=4)
    p.set_dtype(dtype)
    tile = repack.record_pack(tuple(p[name] for name in repack.STOCK_FIELDS), 4)
    mx.eval(tile)
    with ThreadPoolExecutor(1) as pool:
        packed = pool.submit(repack.RepackedLinear, tile, dtype, _evaluated=True).result()
    mx.eval(packed["repacked"])


@nax_only
@pytest.mark.parametrize("warm_up", ["preparing", "starts_late"])
def test_merged_save_writes_stock_layouts_beside_a_warm_up(monkeypatch, tmp_path, warm_up):
    original = []
    model, head, _ = _setup_compact_head(monkeypatch, capture=original, via="none")
    prepared, publish, saver = Event(), Event(), get_ident()
    lock, install, restore = repack.conversion_lock, repack._install_one, repack.restore_model

    class Lock:
        def __enter__(self):
            if get_ident() == saver:
                publish.set()
            return lock.__enter__()

        def __exit__(self, *args):
            return lock.__exit__(*args)

    def paused_install(*args, **kwargs):
        prepared.set()
        assert publish.wait(60)
        return install(*args, **kwargs)

    with ThreadPoolExecutor(1) as pool:
        if warm_up == "preparing":
            monkeypatch.setattr(repack, "conversion_lock", Lock())
            monkeypatch.setattr(repack, "_install_one", paused_install)
            packing = pool.submit(inference.pin_fast_verify, model, True)
            assert prepared.wait(60)

        def restore_then_warm_up(target, **kwargs):
            restore(target, **kwargs)
            if warm_up == "preparing":
                publish.set()
                assert packing.result(60)
            else:
                _pack_from_another_thread(model)

        monkeypatch.setattr(repack, "restore_model", restore_then_warm_up)
        utils.save_merged_model(model, SimpleNamespace(save_pretrained=lambda path: None), tmp_path)
    saved = mx.load(str(tmp_path / "model.safetensors"))
    assert set(saved) == {f"language_model.lm_head.{name}" for name in repack.STOCK_FIELDS}
    for name, data in zip(repack.STOCK_FIELDS, original, strict=True):
        assert np.array_equal(np.array(saved[f"language_model.lm_head.{name}"].view(mx.uint8)), data)
    monkeypatch.setattr(repack, "conversion_lock", lock)
    _pack_from_another_thread(model)
    assert (repack.read_record(head) is not None) == (warm_up == "starts_late")


@nax_only
def test_lora_wraps_stock_layouts_beside_a_warm_up(monkeypatch):
    from mlx_lm.models import llama

    _setup_compact_head(monkeypatch, via="none")
    model = llama.Model(llama.ModelArgs(
        model_type="llama", hidden_size=512, num_hidden_layers=1, intermediate_size=512, num_attention_heads=4,
        rms_norm_eps=1e-5, vocab_size=1024, tie_word_embeddings=False))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=3, class_predicate=lambda _, m: isinstance(m, nn.Linear))
    head = model.eval().lm_head
    monkeypatch.setattr(inference, "_lane_coverage", lambda *_: (None, None, [model], [head]))
    ready = loader._fix_missing_no_grad
    monkeypatch.setattr(loader, "_fix_missing_no_grad", lambda m: _pack_from_another_thread(m) or ready(m))
    loader.FastMLXModel.get_peft_model(model, r=4, target_modules=["q_proj", "lm_head"], use_gradient_checkpointing=False)
    assert model.lm_head.linear is head and type(head) is nn.QuantizedLinear


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("change", ["save_weights", "set_dtype", "restore_model"])
def test_restoring_a_repacked_projection_makes_an_inference_only_model_enter_afresh(monkeypatch, tmp_path, bits, change):
    model, head, _ = _setup_compact_head(monkeypatch, fast_verify=True, env="0", bits=bits)
    assert type(head) is not nn.QuantizedLinear
    inference.serve_inference_only(model)
    resident = vars(model)[inference._RESIDENT_SCOPES]
    version = resident.version()
    if change == "save_weights":
        model.save_weights(str(tmp_path / "model.safetensors"))
    elif change == "set_dtype":
        model.set_dtype(mx.float16)
    else:
        monkeypatch.setattr(repack, "has_tiles", lambda: True)
        repack.restore_model(model)
    assert resident.version() != version
    inference.release_inference_only(model)


def test_frozen_repacked_record_input_vjp(monkeypatch):
    _, head, _ = _setup_compact_head(monkeypatch, fast_verify=True, env="0")
    assert not head.trainable_parameters()
    stock = copy(head)
    x = mx.random.normal((1, 33, 512), key=mx.random.key(67)).astype(mx.bfloat16)
    dy = mx.random.normal((1, 33, 1024), key=mx.random.key(82)).astype(x.dtype)
    for m in (1, 2, 8, 16, 24, 32, 33):
        ref = mx.grad(lambda v: (stock(v) * dy[:, :m]).sum())(x[:, :m])
        got = mx.grad(lambda v: (head(v) * dy[:, :m]).sum())(x[:, :m])
        assert mx.allclose(got, ref, rtol=0.01, atol=0.01).item(), m
    def loss(v):
        ys = inference._lane_projections((head, head), v, ())
        return ((ys[0] + ys[1]) * dy[:, :8]).sum()
    ref = mx.grad(lambda v: (2 * stock(v) * dy[:, :8]).sum())(x[:, :8])
    assert mx.allclose(mx.grad(loss)(x[:, :8]), ref, rtol=0.01, atol=0.01).item()


@nax_only
@pytest.mark.parametrize("refused", [None, 0, 2])
def test_grouped_half_mixed_bits_preserves_output_mapping(monkeypatch, refused):
    route = (4, "contiguous", "half", "inline", 32)
    profile = repack.RepackProfile(route, route, route, route)
    folded = profile._replace(wide=(4, "contiguous", "spread", "inline", 32))
    x = mx.random.normal((1, 16, 512), key=mx.random.key(61)).astype(mx.bfloat16)
    snapshots, expected = [], []
    for i, bits in enumerate((3, 5, 3, 5)):
        n = (1 + i % 3) * 32
        rng = np.random.default_rng(i)
        source = list(mx.quantize(mx.zeros((n, 512), dtype=x.dtype), group_size=64, bits=bits))
        source[0] = mx.array(rng.integers(0, 2**32, source[0].shape, dtype=np.uint32))
        source[1:] = mx.full((n, 8), 0.125, x.dtype), mx.full((n, 8), -0.5, x.dtype)
        member = folded if i == refused else profile
        snapshots.append(repack._RecordSnapshot(repack.record_pack(source, bits), (n, 512, x.dtype), bits, member))
        expected.append(repack._fp64(x[0], source, bits))
    monkeypatch.setattr(repack, "_live", {0: True})
    monkeypatch.setattr(repack, "read_record", snapshots.__getitem__)
    with patch.object(repack, "record_lane_many", wraps=repack.record_lane_many) as launch:
        actual = inference._lane_projections(tuple(range(4)), x, ())
        mx.eval(actual)
    expected_three_bit = "half" if refused is None else "spread"
    assert {call.args[3]: call.args[6] for call in launch.call_args_list} == {3: expected_three_bit, 5: "half"}
    assert set(actual) == set(range(4))
    for i, reference in enumerate(expected):
        assert actual[i][0].shape == reference.shape
        assert _ulps(actual[i][0], reference).max() <= 0.5


def _unwrap_verify():
    from mlx_vlm.models import quantized_verifier as verifier
    from mlx_vlm.speculative.ops import linear as ops
    for mod, names in ((verifier, ("_can_optimized_affine_linear", "optimized_affine_linear", "optimized_affine_linears")),
                       (ops, ("_target_verify_optimized_affine_linear", "_target_verify_quantized_linears", "_decode_quantized_linears_fused"))):
        for n in names: setattr(mod, n, getattr(getattr(mod, n), "_unsloth_exact_route_of", getattr(mod, n)))
    repack._install_verify.cache_clear()
    return verifier, ops


def test_the_verify_repack_accepts_the_installed_verifier_as_loads_leave_it():
    import mlx_vlm
    from packaging.version import Version
    verifier = pytest.importorskip("mlx_vlm.models.quantized_verifier")
    if Version(mlx_vlm.__version__) < Version("0.8.4"):
        pytest.skip("older verifiers fall back")
    if not loader._exact_verify_sums_promoted:
        assert repack._verify_source_digest(verifier) in repack._NATIVE_DIGESTS
    loader._ensure_exact_verify_sums_promoted()
    assert repack._verify_source_digest(verifier) in repack._NATIVE_DIGESTS


@nax_only
def test_target_repack_walk_uses_lane_coverage_for_both_layouts(monkeypatch):
    root = nn.Module().eval()
    for name, bits in (("k_proj", 4), ("v_proj", 3), ("outside", 4)):
        root[name] = _qlinear(1024, 2048, bits=bits, freeze=True)
    k, v, stock = root.k_proj, root.v_proj, root.outside
    x = mx.random.normal((1, 3, 1024), key=mx.random.key(137)).astype(mx.bfloat16)
    expected = [k(x), v(x), v(x[:, :1])]
    exact = mx.concatenate([k(x[:, i:i+1]) for i in range(2)], axis=1)
    mx.eval(*expected, exact)
    profile = repack.RepackProfile((4, 1), repack._SMALL_ROWS, *[(4, "contiguous", "spread", "inline", 32)] * 2, one=repack._SMALL_ROWS)
    monkeypatch.setattr(inference, "_lane_coverage", lambda *a: (None, None, [root], [k, v]))
    served = set()
    monkeypatch.setattr(repack, "cached", lambda key, run, *args: served.add(repack.served_widths.get()) or run())
    monkeypatch.setattr(repack, "_calibrate", lambda *a, **kw: profile)
    monkeypatch.setattr(repack, "_calibrate_tile", lambda *a, **kw: (1 << 1) | (1 << 3))
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    for tile, widths in ((8, range(5, 9)), (16, range(9, 17))):
        monkeypatch.setattr(inference, "lane_tile_rows", lambda model: tile)
        assert repack._served_widths(root) == tuple(widths)
    root.layer = nn.Module()
    root.layer.switch_mlp = None
    assert repack._served_widths(root) == tuple(range(3, 9))
    try:
        verifier, ops = _unwrap_verify()
        hooks = lambda: (verifier._can_optimized_affine_linear, verifier.optimized_affine_linear, verifier.optimized_affine_linears, ops._decode_quantized_linears_fused)
        for worth, bits, want in ((False, 4, False), (True, 4, True), (True, 3, True)):
            m = nn.Module().eval(); m.p = _qlinear(1024, 2048, bits=bits, freeze=True)
            _unwrap_verify()
            with monkeypatch.context() as mp:
                mp.setattr(inference, "_lane_coverage", lambda *a, _m=m: (None, None, [_m], [_m.p]))
                mp.setattr(repack, "worth_repacking", lambda *_, _w=worth: _w)
                repack.repack_target(m)
            assert all(hasattr(fn, "_unsloth_exact_route_of") is want for fn in hooks())
        m = nn.Module().eval(); m.p = _qlinear(1024, 2048, bits=3, freeze=True); _unwrap_verify()
        with monkeypatch.context() as mp:
            mp.setattr(inference, "_lane_coverage", lambda *a, _m=m: (None, None, [_m], [_m.p]))
            mp.setattr(repack, "_NATIVE_DIGESTS", set()); mp.setattr(repack, "_stock_operand", lambda *a: pytest.fail("prepared"))
            assert not repack.verify_compatible() and repack.repack_target(m) is None and not any(hasattr(fn, "_unsloth_exact_route_of") for fn in hooks())
        served.clear(); _unwrap_verify()
        repack.repack_target(root)
        assert all(hasattr(fn, "_unsloth_exact_route_of") for fn in hooks()) and mx.array_equal(verifier.optimized_affine_linear(k, x[:, :2]), exact).item()
        assert all(fn.__code__.co_varnames[:2] == fn._unsloth_exact_route_of.__code__.co_varnames[:2] for fn in hooks())
    finally:
        if not hasattr(verifier.optimized_affine_linear, "_unsloth_exact_route_of"): repack.install_verify()
    assert served == {tuple(range(3, 9))}
    assert root.k_proj is k and type(k) is repack.RepackedLinear
    assert root.v_proj is v and type(v) is repack.RepackedRecordLinear
    assert type(stock) is nn.QuantizedLinear
    mid = []
    def _fail_tile(*a): mid.append(repack._live_epoch[0]); raise RuntimeError("boom")
    with monkeypatch.context() as mp, pytest.raises(RuntimeError):
        mp.setattr(repack, "track_tile", _fail_tile); k._adopt_target(stock)
    assert repack._live_epoch[0] > mid[0] and type(stock) is nn.QuantizedLinear
    with (patch.object(repack, "small_rows", wraps=repack.small_rows) as reads,
          patch.object(repack.RepackedLinear, "_small_row_product", autospec=True,
                       side_effect=repack.RepackedLinear._small_row_product) as tile_reads):
        batched = x.reshape(3, 1, -1)
        pairs = [(k._one_row(x[:, :1]), k(x[:, :1])), (k._one_row(batched), k._qmv(batched)),
                 (inference._lane_rows(k, x, {}, packed=True), expected[0]), (k(x), expected[0]), (v(x), expected[1]), (v(x[:, :1]), expected[2])]
        assert [i for i, (got, want) in enumerate(pairs) if not mx.array_equal(got, want).item()] == []
    assert [call.args[2] for call in tile_reads.call_args_list] == [1, 1, 3, 3]
    assert [call.args[0].shape[0] for call in reads.call_args_list if call.args[2] == 3] == [3, 1]
    peers = [repack.RepackedLinear(k.repacked, k.dtype) for _ in range(2)]
    for p in (k, *peers):
        p._unsloth_lane_qmm = True
        vars(p)["_unsloth_lane_qmm_ready"] = {inference._lane_ready_key(p, x): (None, p._lane_signature(x.dtype))}
    launches = []
    launch = lambda x, weights, *_a, **_k: (launches.append(len(weights)), [x] * len(weights))[1]
    monkeypatch.setattr(matmul, "lane_packed_qmms", launch)
    monkeypatch.setattr(matmul, "lane_qmms", launch)
    stock._unsloth_lane_qmm = True
    vars(stock)["_unsloth_lane_qmm_ready"] = {inference._lane_ready_key(stock, x): (None, k._lane_signature(x.dtype))}
    with patch.object(matmul, "lane_qmms_reader", return_value="scales") as reader:
        assert set(inference._lane_projections([k, v, peers[0], stock, peers[1], v], x, ())) == {2, 3, 4}
    assert launches == [2, 1]
    assert reader.call_count == 1 and reader.call_args.args[0] == 2048
    k._unsloth_lane_verify_scopes, k._repack_small_rows = 1, 0
    assert inference._lane_projections([k, k], x, ()) == {}
    with patch.object(inference, "_verify_projection_rows", wraps=inference._verify_projection_rows) as serve:
        assert mx.array_equal(repack._tile_exact_product(k, x[0, :2]), exact[0]).item()
    assert serve.called and serve.call_args.args[1] == (k,)
    root.set_dtype(mx.float16)
    assert type(k) is nn.QuantizedLinear and k.scales.dtype == mx.float16


def test_unrepacked_hot_paths_and_nax_forwarding(monkeypatch):
    p1, p2 = (_qlinear(1024, 1024, bits=4, group_size=64, freeze=True) for _ in range(2))
    p1._unsloth_lane_verify_scopes = p2._unsloth_lane_verify_scopes = 1
    x = mx.random.normal((1, 3, 1024), key=mx.random.key(91)).astype(mx.bfloat16)
    expected = tuple(mx.concatenate([p(x[:, i:i + 1]) for i in range(3)], axis=1) for p in (p1, p2))
    live, captures, locks, orig_capture, orig_lock, orig_stock = {}, [], [], repack.capture_source, repack.publication_lock, inference._stock_source
    monkeypatch.setattr(repack, "_live", live)
    for k, v in (("serving", True), ("verify_checks", {}), ("lane", True)): monkeypatch.setattr(inference._VERIFY_STATE, k, v, raising=False)
    for p in (p1, p2): inference._qmv_rows_kernel(p)
    inference._batched_weights(p1)
    monkeypatch.setattr(repack, "publication_lock", type("_L", (), {"__enter__": lambda s: (locks.append(1), orig_lock.__enter__())[1], "__exit__": lambda s, *a: orig_lock.__exit__(*a)})())
    monkeypatch.setattr(repack, "capture_source", lambda m: captures.append(m) or orig_capture(m))
    assert repack.read_repacked(p1) is repack._NO_REPACKED and inference._code_shape(p1) == p1.weight.shape and inference._batched_weights(p1)[0].shape == (1, *p1.weight.shape)
    out_fast = inference._verify_qmv_rows(lambda: pytest.fail("qmv_rows"), (p1, p2), x)
    assert inference._lane_projections((p1, p2), x, ()) == {} and inference._verify_lane(p1, x, ()) is None and locks == [] and captures == []
    monkeypatch.setattr(inference, "_stock_source", lambda p: (live.__setitem__(0, True), orig_stock(p))[1])
    out_race = inference._verify_qmv_rows(lambda: pytest.fail("qmv_rows"), (p1, p2), x)
    assert len(locks) == 1 and len(captures) == 2
    live.clear(); locks.clear(); captures.clear()
    monkeypatch.setattr(inference, "_stock_source", lambda p: (repack._live_epoch.__setitem__(0, repack._live_epoch[0] + 1), orig_stock(p))[1])
    out_aba = inference._verify_qmv_rows(lambda: pytest.fail("qmv_rows"), (p1, p2), x)
    mx.eval(*expected, *out_fast, *out_race, *out_aba)
    assert len(locks) == 1 and len(captures) == 2 and all(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item() and mx.array_equal(a.view(mx.uint16), c.view(mx.uint16)).item() and mx.array_equal(a.view(mx.uint16), d.view(mx.uint16)).item() for a, b, c, d in zip(out_fast, expected, out_race, out_aba))
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
    assert not inference._verify_qmv_rows_off() and (inference._VERIFY_STATE.verify_checks.clear() or inference._verify_qmv_rows_off())
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    drafter, target = DFlash2DraftModel.__new__(DFlash2DraftModel), nn.Module()
    nn.Module.__init__(drafter); target.lm_head = drafter.lm_head = p1
    monkeypatch.setattr(nax, "nax_available", lambda: True); monkeypatch.setattr(inference, "fast_verify_requested", lambda _: True)
    monkeypatch.setattr(repack, "install_verify_argmax", lambda: pytest.fail("verify wrappers installed for a stock head"))
    assert not inference.share_drafter_vocabulary(drafter, target)
    monkeypatch.setattr(matmul, "_lane_codes_probe_passed", lambda: True)
    for nax_on in (True, False):
        calls = []
        monkeypatch.setattr(nax, "nax_available", lambda _v=nax_on, _c=calls: _c.append(1) or _v)
        for bits in (3, 4, 8):
            calls.clear(); g = matmul.lane_qmm_geometry(6, 8192, 2560, 64, bits=bits, dtype=mx.bfloat16, packed=False)
            assert len(calls) == 1; calls.clear()
            assert matmul.lane_qmm_geometry(6, 8192, 2560, 64, bits=bits, dtype=mx.bfloat16, packed=False, nax_on=nax_on) == g and matmul._lane_code_reader(6, 8192, 2560, 64, bits, mx.bfloat16, nax_on=nax_on) == ("codes" if nax_on and bits == 3 else None) and matmul.lane_qmms_reader(8192, 2560, 64, bits, mx.bfloat16, rows=6, nax_on=nax_on) == (g[2] if g[1] == "simd" else g[1]) and (bits == 3 or matmul._lane_code_reader(6, 8192, 2560, 64, bits, mx.bfloat16) is None) and calls == []


@nax_only
@pytest.mark.parametrize("grouped", (False, True))
def test_wide_repack_vote_follows_verifier_input_and_weight_bits(monkeypatch, grouped):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
    class Forward(Qwen3_5BatchInvariantForward):
        def __call__(self, model, ids, *, cache):
            x = model.norm(model.embedding(ids))
            return self._linears(covered, x) if grouped else self._linear(model.projection, x)
    model, size = nn.Module(), 3072
    model.layers = []
    model.embedding, model.norm = nn.Embedding(32, size), nn.RMSNorm(size)
    model.projection = p = nn.QuantizedLinear(size, size, group_size=128, bits=3, bias=False)
    model.eval().freeze().set_dtype(mx.bfloat16)
    covered = [p, *(nn.QuantizedLinear(size, 2048, group_size=128, bits=2).eval() for _ in range(2))]
    monkeypatch.setattr(inference, "_lane_coverage", lambda *_: (None, Forward, [model], covered))
    assert repack._repack_one(p, Counter(id(p[key]) for key in repack.STOCK_FIELDS), head=False)
    for dtype, nax_on, vote in ((mx.bfloat16, "1", 16), (mx.float32, "1", 8), (mx.bfloat16, "0", 8)):
        model.norm.set_dtype(dtype)
        monkeypatch.setenv("UNSLOTH_MLX_NAX", nax_on)
        assert inference.lane_tile_rows(model) == vote


@nax_only
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("shortlist_differs", [False, True])
def test_head_tile_checks_shortlist_outputs_past_the_verify_widths(monkeypatch, shortlist_differs, bits):
    stock = nn.QuantizedLinear(512, 1024, bias=False, bits=bits).eval().freeze()
    source = mx.quantize(mx.ones((1024, 512), mx.bfloat16), group_size=64, bits=bits)
    stock.update(dict(zip(repack.STOCK_FIELDS, source)))
    tile = repack.RepackedLinear(matmul.lane_pack(*source, 64, bits=bits), mx.bfloat16, bits=bits)
    monkeypatch.setattr(repack, "_inputs", lambda k, dtype: mx.ones((matmul.LANE_QMM_MAX_ROWS, k), dtype))
    monkeypatch.setattr(repack, "install_verify_argmax", lambda: True)
    monkeypatch.setattr(inference, "_sparse_head_candidates", lambda head, x, *_: (
        mx.full((len(x), 2), shortlist_differs and head is not stock and len(x) == 15, mx.uint32), mx.zeros((len(x), 2))))
    assert (repack._calibrate_tile(stock, tile, source, True) is None) == shortlist_differs


@nax_only
@pytest.mark.parametrize("case", ["lane", "small", "error", "exact"])
def test_tile_calibration_offers_small_rows_through_width_eight(monkeypatch, case):
    stock = nn.QuantizedLinear(512, 64, bias=False, bits=4).eval()
    source = mx.quantize(mx.ones((64, 512), mx.bfloat16), group_size=64, bits=4)
    stock.update(dict(zip(repack.STOCK_FIELDS, source)))
    tile = repack.RepackedLinear(matmul.lane_pack(*source, 64), mx.bfloat16)
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 32 if case == "exact" else 4)
    monkeypatch.setattr(repack, "_inputs", lambda k, dtype: mx.full((32, k), case != "exact", dtype))
    seen = []
    def observe(p, x, m):
        seen.append(m)
        return mx.full((m, p.repacked.shape[0]), x.shape[1], x.dtype)
    def sample(m, tile, x, use_small):
        if (case == "error" and m == 16) or (case == "small" and m in (6, 8) and not use_small):
            return mx.zeros((m, 64), x.dtype)
        if case == "exact" and m == 24:
            return mx.full((m, 64), 0x8000, mx.uint16).view(x.dtype)
        return tile._small_row_product(x, m) if use_small else stock(x)
    monkeypatch.setattr(repack, "_tile_sample", sample)
    monkeypatch.setattr(repack.RepackedLinear, "_small_row_product", observe)
    mask = (1 << 6) | (1 << 8) if case == "small" else 0
    assert repack._calibrate_tile(stock, tile, source, False) == (None if case in ("error", "exact") else mask)
    assert seen == ([6, 8] if case == "small" else [])
    monkeypatch.setattr(repack, "cached", lambda *_: mask)
    monkeypatch.setattr(repack.RepackedLinear, "from_stock", classmethod(lambda *_: tile))
    assert (repack._prepare_tile(stock, source, 64, 8, mx.bfloat16, False) is None) is (case in ("error", "exact"))


@nax_only
@pytest.mark.parametrize("failure", [None, "owner", "narrow", "mixed"])
def test_grouped_publication_admits_by_launch_outputs_and_rolls_back_as_a_unit(monkeypatch, failure):
    class Verifier:
        def _attention(self, layer, x):
            return self._linears((layer.first, layer.second), x)
        def _feed_forward(self, layer, x):
            return self._linears((layer.second, layer.third), x)
    root = nn.Module()
    root.first, root.second, root.third = [_qlinear(512, 64, bits=3, freeze=True) for _ in range(3)]
    if failure == "mixed":  # another group size runs its own launch, so its outputs do not count toward this one's
        root.second = _qlinear(512, 64, group_size=128, bits=3, freeze=True)
    linears = (root.first, root.second, root.third)
    ids = tuple(map(id, linears))
    groups, = repack._publication_groups(root, Verifier, set(ids))
    assert [tuple(map(id, call)) for call in groups] == [ids[:2], ids[1:]]
    owners = Counter(id(p[field]) for p in linears for field in repack.STOCK_FIELDS)
    mx.eval(*(original := [p.scales.astype(mx.float32) for p in linears]))
    held = root.second.scales if failure == "owner" else None
    profile = repack.RepackProfile((4, 1), (4, 1), *[(4, "contiguous", "spread", "inline", 32)] * 2)
    def prepare(p, source, n, groups, dtype, head, *, grouped, verifier):
        assert grouped
        tile = repack.RepackedRecordLinear(repack._convert(source, p.bits, p.group_size), dtype, group_size=p.group_size,
                                 bits=p.bits)
        vars(tile)["_repack_profile"] = profile
        return tile
    monkeypatch.setattr(repack, "_install_record", prepare)
    monkeypatch.setattr(repack, "_REPACK_MIN_ELEMENTS", 128 * 512 + (failure == "narrow"))
    repack._repack_group(groups, linears, owners, None, Verifier, set(ids))
    assert [repack.read_record(p) is not None for p in linears] == [failure is None] * 3
    assert all(mx.array_equal(p.scales.astype(mx.float32), s).item() for p, s in zip(linears, original))
    if held is not None:
        assert root.second.scales is held


def test_repacked_decode_submit_waits_for_staged_ple_fills(monkeypatch):
    stock = nn.QuantizedLinear(512, 64, bias=False, bits=4).eval().freeze()
    stock.set_dtype(mx.bfloat16)
    fields = tuple(stock[k] for k in repack.STOCK_FIELDS)
    tile = repack.RepackedLinear(matmul.lane_pack(*fields, 64, bits=4), mx.bfloat16, group_size=64, bits=4)
    src = mx.random.normal((1, 1, 512), key=mx.random.key(73)).astype(mx.bfloat16)
    expected = stock(src)
    mx.eval(src, expected)
    buf = mx.zeros((1, 1, 512), mx.bfloat16)
    mx.eval(buf)
    src_bits = np.array(src.view(mx.uint16))
    buf_view = np.asarray(buf.view(mx.uint16))

    def fill():
        buf_view[:] = src_bits

    fill.abandon = lambda: None
    monkeypatch.setattr(repack, "_DECODE_SUBMIT_BYTES", 1)
    token = generate._PACKED_DECODE_BYTES.set(0)
    offload.STAGED_FILLS.fills, offload.STAGED_FILLS.held, offload.STAGED_FILLS.submit_after = [fill], [], 0
    try:
        y = tile(buf)
        assert offload.STAGED_FILLS.held == [(y,)]
        mx.synchronize()
        offload.read_staged()
        assert mx.array_equal(y.view(mx.uint16), expected.view(mx.uint16)).item()
        with patch.object(mx, "async_eval", wraps=mx.async_eval) as submit:
            z = tile(src)
            assert submit.called
            assert mx.array_equal(z.view(mx.uint16), expected.view(mx.uint16)).item()
    finally:
        offload.STAGED_FILLS.fills = offload.STAGED_FILLS.held = None
        offload.STAGED_FILLS.submit_after = 0
        generate._PACKED_DECODE_BYTES.reset(token)


@nax_only
def test_target_repack_runs_under_disk_offload_and_leaves_offloaded_modules_intact(monkeypatch, tmp_path):
    from mlx.utils import tree_flatten
    from mlx_lm.models.switch_layers import SwitchGLU
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    import mlx_vlm.models.qwen3_5.speculative_verifier  # noqa: F401

    root = LanguageModel.__new__(LanguageModel)
    nn.Module.__init__(root)
    root.proj = nn.QuantizedLinear(512, 64, bias=False, bits=4)
    root.lm_head = nn.QuantizedLinear(512, 1024, bias=False, bits=3)
    root.embed_tokens_per_layer = nn.QuantizedEmbedding(32, 64, group_size=64, bits=4)
    root.mlp = nn.Module()
    root.mlp.top_k = 2
    root.mlp.switch_mlp = SwitchGLU(512, 64, 16)
    nn.quantize(root.mlp.switch_mlp, group_size=64, bits=4)
    root.set_dtype(mx.bfloat16)
    root.eval().freeze()
    mx.eval(root.parameters())
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(root.parameters())))

    ple_rep = offload.offload_ple(root, str(tmp_path), 1.0)
    exp_rep = offload.offload_experts(root, str(tmp_path), 0.5)
    root._unsloth_offload = {"ple": ple_rep, "experts": exp_rep}
    disk_ple, disk_exp = root.embed_tokens_per_layer, root.mlp.switch_mlp
    assert isinstance(disk_ple, offload.DiskEmbedding) and isinstance(disk_exp, offload.OffloadSwitchGLU)

    x = mx.random.normal((1, 5, 512), key=mx.random.key(89)).astype(mx.bfloat16)
    ids = mx.array([[1, 7, 15, 23, 31]], mx.int32)
    routes = mx.array([[[0, 9], [3, 14], [1, 11], [6, 15], [2, 8]]], mx.int32)
    ref_proj, ref_head, ref_ple, ref_exp = root.proj(x), root.lm_head(x), disk_ple(ids), disk_exp(x, routes)
    mx.eval(ref_proj, ref_head, ref_ple, ref_exp)

    seen_before = [table.seen.copy() for table in disk_ple._tables]
    slots_before = (disk_exp._slots.calls, disk_exp._slots.hits, disk_exp._slots.misses, disk_exp._slots.slot_of.copy())

    _, _, languages, covered = inference._lane_coverage(root, None)
    assert languages == [root]
    assert set(map(id, covered)) == {id(root.proj), id(root.lm_head)}

    profile = repack.RepackProfile((4, 1), repack._SMALL_ROWS, *[(4, "contiguous", "spread", "inline", 32)] * 2, one=repack._SMALL_ROWS)
    monkeypatch.setattr(repack, "cached", lambda key, run, *args: run())
    monkeypatch.setattr(repack, "_calibrate", lambda *a, **kw: profile)
    monkeypatch.setattr(repack, "_calibrate_tile", lambda *a, **kw: 0)
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    monkeypatch.setattr(repack, "_check_head", lambda *_: True)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    repack.repack_target(root)

    assert type(root.proj) is repack.RepackedLinear
    assert type(root.lm_head) is repack.RepackedRecordLinear
    assert root.embed_tokens_per_layer is disk_ple and root.mlp.switch_mlp is disk_exp
    assert all(np.array_equal(table.seen, before) for table, before in zip(disk_ple._tables, seen_before))
    assert (disk_exp._slots.calls, disk_exp._slots.hits, disk_exp._slots.misses) == slots_before[:3]
    assert np.array_equal(disk_exp._slots.slot_of, slots_before[3])
    assert mx.array_equal(root.proj(x).view(mx.uint16), ref_proj.view(mx.uint16)).item()
    assert mx.allclose(root.lm_head(x), ref_head, rtol=0.02, atol=0.02).item()
    assert mx.array_equal(disk_ple(ids).view(mx.uint16), ref_ple.view(mx.uint16)).item()
    assert mx.array_equal(disk_exp(x, routes).view(mx.uint16), ref_exp.view(mx.uint16)).item()


@nax_only
def test_draft_repack_runs_under_disk_offload_with_bitwise_outputs():
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.QuantizedLinear(512, 64, bias=False, bits=4)
            self.o_proj = nn.QuantizedLinear(512, 64, bias=False, bits=4)
            self.k_proj = nn.Linear(512, 64, bias=False)

        def _project_kv(self, x):
            return self.k_proj(x)

    draft = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(draft)
    layer = nn.Module()
    layer.self_attn = Attn()
    layer.mlp = nn.Module()
    for name in ("gate_proj", "up_proj", "down_proj"):
        layer.mlp[name] = nn.QuantizedLinear(512, 64, bias=False, bits=4)
    draft.layers = [layer]
    draft.set_dtype(mx.bfloat16)
    draft.eval().freeze()

    x = mx.random.normal((1, 6, 512), key=mx.random.key(97)).astype(mx.bfloat16)
    projs = (layer.self_attn.q_proj, layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    expected = [p(x) for p in projs]
    mx.eval(*expected)

    target = nn.Module().eval()
    target._unsloth_offload = {"experts": {"layers": 1}}
    vars(target)[inference._FAST_VERIFY_PIN] = True
    repack.repack_draft(draft, target)

    after = (layer.self_attn.q_proj, layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    assert all(type(p) is repack.RepackedLinear for p in after)
    assert all(mx.array_equal(p(x).view(mx.uint16), ref.view(mx.uint16)).item() for p, ref in zip(after, expected))


@nax_only
@pytest.mark.parametrize("bits", [3, 4])
def test_share_drafter_vocabulary_runs_under_disk_offload(bits):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    stock = nn.QuantizedLinear(512, 1024, bias=False, bits=bits).eval().freeze()
    stock.set_dtype(mx.bfloat16)
    source = tuple(stock[k] for k in repack.STOCK_FIELDS)
    if bits == 3:
        head = repack.RepackedRecordLinear(repack.record_pack(source, bits), mx.bfloat16, group_size=64, bits=bits)
        route = (4, "contiguous", "spread", "inline", 32)
        vars(head)["_repack_profile"] = repack.RepackProfile((4, 1), repack._SMALL_ROWS, route, route, one=repack._SMALL_ROWS)
    else:
        head = repack.RepackedLinear(matmul.lane_pack(*source, 64, bits=bits), mx.bfloat16, group_size=64, bits=bits)

    target = nn.Module().eval()
    target.lm_head = head
    target._unsloth_offload = {"experts": {"layers": 1}}
    vars(target)[inference._FAST_VERIFY_PIN] = True

    companion = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(companion)
    companion.config = SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=None, mask_token_id=0)
    companion.lm_head = head
    companion.eval()

    assert inference.share_drafter_vocabulary(companion, target)
    assert companion.lm_head is target.lm_head is head
    assert "_unsloth_vocabulary_native" in vars(type(companion))
    x = mx.random.normal((1, 6, 512), key=mx.random.key(101)).astype(mx.bfloat16)
    expected = head(x) if bits == 3 else matmul.lane_packed_qmms(x[0], [head.repacked], 64, bits=bits, record=False)[0][None]
    assert mx.array_equal(companion._logits(x).view(mx.uint16), expected.view(mx.uint16)).item()


@nax_only
def test_repack_session_reuses_shape_checks_and_keeps_per_weight_tile_checks(monkeypatch, tmp_path):
    from mlx.utils import tree_flatten
    monkeypatch.setattr(repack, "_CACHE_PATH", tmp_path)
    monkeypatch.setattr(repack, "_READY", {})
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    monkeypatch.setattr(nax, "int8_prefill_min_rows", lambda n, k: 17)
    counts, baseline_ns = Counter(), []
    for obj, attr in ((repack, "_calibrate_tile"), (repack, "_tile_mask_accurate"),
                      (repack, "verify_matches"), (inference, "_nax_int8_quantized_sample")):
        orig = getattr(obj, attr)
        monkeypatch.setattr(obj, attr, lambda *a, _o=orig, _k=attr, **k: (counts.__setitem__(_k, counts[_k] + 1), _o(*a, **k))[1])
    orig_agree, orig_within, orig_base = inference._nax_int8_qmm_agree_expr, repack._verify_error_within, repack._stock_baselines
    monkeypatch.setattr(inference, "_nax_int8_qmm_agree_expr",
                        lambda *a, **k: (counts.__setitem__("agree", counts["agree"] + 1),
                                         mx.array(False) if counts["agree"] in (1, 4) else orig_agree(*a, **k))[1])
    monkeypatch.setattr(repack, "_verify_error_within",
                        lambda *a, **k: False if counts["_tile_mask_accurate"] == 3 else orig_within(*a, **k))
    monkeypatch.setattr(repack, "_stock_baselines", lambda src, *a, **k: (baseline_ns.append(src[1].shape[0]), orig_base(src, *a, **k))[1])

    root = nn.Module()
    for i, bias in enumerate((False, False, False, False, True)):
        p = nn.QuantizedLinear(1024, 2048, bias=bias, bits=4)
        p.set_dtype(mx.bfloat16)
        root[f"p{i}"] = p
    root.p2.scales = mx.full(root.p2.scales.shape, nax._INT8_BF16_OPERAND_LIMIT * 2, mx.bfloat16)
    root.eval().freeze()
    projs = tuple(root[f"p{i}"] for i in range(5))
    x = mx.random.normal((1, 4, 1024), key=mx.random.key(41)).astype(mx.bfloat16)
    expected = [p(x) for p in projs]
    mx.eval(*expected)
    assert repack.install_verify()
    owners = Counter(id(v) for _, v in tree_flatten(root.parameters()))
    with repack._optional_repack():
        for p in reversed(projs):
            repack._repack_one(p, owners, head=False)
    assert [type(p) is repack.RepackedLinear for p in projs] == [False, True, True, True, True]
    assert counts["_calibrate_tile"] == 2 and counts["_tile_mask_accurate"] == 3 and counts["verify_matches"] == 2
    assert counts["_nax_int8_quantized_sample"] == 1 and counts["agree"] == 4 and 128 in baseline_ns
    int8_states = [None if vars(p).get("_unsloth_repacked_int8_ready") is None else vars(p)["_unsloth_repacked_int8_ready"][1] for p in projs[1:]]
    assert int8_states == [None, False, True, None]
    assert all(repack._same_bits(p(x), want) for p, want in zip(projs, expected, strict=True))
    assert repack._REPACK_SESSION.get() is None


@nax_only
def test_repack_session_keeps_per_weight_record_accuracy_and_half_codebooks(monkeypatch, tmp_path):
    from mlx.utils import tree_flatten
    monkeypatch.setattr(repack, "_CACHE_PATH", tmp_path)
    monkeypatch.setattr(repack, "_READY", {})
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    counts, checked_widths, wide_ns = Counter(), [], []
    for attr in ("_calibrate", "_validate_profile"):
        orig = getattr(repack, attr)
        monkeypatch.setattr(repack, attr, lambda *a, _o=orig, _k=attr, **k: (counts.__setitem__(_k, counts[_k] + 1), _o(*a, **k))[1])
    orig_check, orig_base = repack._check_profiles, repack._stock_baselines
    def wrapped_check(*a, **k):
        if len(a) == 9:
            checked_widths.append(tuple(a[7]))
            if len(checked_widths) in (2, 3):
                return (False, False) if len(checked_widths) == 2 else (True, False)
        return orig_check(*a, **k)
    monkeypatch.setattr(repack, "_check_profiles", wrapped_check)

    def qbf16(n):
        p = nn.QuantizedLinear(512, n, bias=False, bits=3)
        p.set_dtype(mx.bfloat16)
        return p

    root, projs = nn.Module(), []
    for i, exact_half in enumerate((True, True, True, False)):
        p = qbf16(96)
        p.scales, p.biases = mx.full((96, 8), 0.125 if exact_half else 2**-12, mx.bfloat16), mx.full((96, 8), -0.5, mx.bfloat16)
        root[f"r{i}"] = p.eval().freeze()
        projs.append(p)
    assert repack.install_verify()
    owners = Counter(id(v) for _, v in tree_flatten(root.eval().freeze().parameters()))
    with repack._optional_repack():
        for p in reversed(projs):
            repack._repack_one(p, owners, head=False)
    assert all(type(p) is repack.RepackedRecordLinear for p in projs) and counts["_calibrate"] == 2 and counts["_validate_profile"] == 3
    assert all(1 not in w for w in checked_widths) and [vars(p)["_repack_profile"].wide[2] for p in projs] == ["spread", "half", "half", "spread"]

    # N=8192 3-bit uses the codes reader while N=128 does not; weight 2 must keep the full-N baseline.
    monkeypatch.setattr(repack, "_check_profiles", orig_check)
    monkeypatch.setattr(repack, "_stock_baselines", lambda src, *a, **k: (wide_ns.append(src[1].shape[0]), orig_base(src, *a, **k))[1])
    wide_root, wide_projs = nn.Module(), [qbf16(8192).eval().freeze() for _ in range(2)]
    for i, p in enumerate(wide_projs):
        wide_root[f"w{i}"] = p
    wide_owners = Counter(id(v) for _, v in tree_flatten(wide_root.eval().freeze().parameters()))
    with repack._optional_repack():
        for p in reversed(wide_projs):
            repack._repack_one(p, wide_owners, head=False)
    assert all(type(p) is repack.RepackedRecordLinear for p in wide_projs) and wide_ns == [8192, 8192]
    assert repack._REPACK_SESSION.get() is None


@nax_only
def test_batched_probes_and_stock_prefix_row_cache(monkeypatch):
    # _settled_batch synchronizes only on mismatch.
    syncs = [0]
    orig_sync = mx.synchronize
    monkeypatch.setattr(mx, "synchronize", lambda: (syncs.__setitem__(0, syncs[0] + 1), orig_sync())[1])
    a = mx.array([1, 2], mx.uint16)
    assert repack._settled_batch([mx.array_equal(a, a)]) == [True] and syncs[0] == 0
    assert repack._settled_batch([mx.array_equal(a, a), mx.array_equal(a, a + 1)]) == [True, False] and syncs[0] == 1

    # _stock_prefix_cache reuses verified lane_qmm prefixes and incremental fp32 reference rows.
    p = nn.QuantizedLinear(512, 128, bias=False, bits=4).eval().freeze()
    p.set_dtype(mx.bfloat16)
    source = (p.weight, p.scales, p.biases)
    x = repack._inputs(512, mx.bfloat16)
    mx.eval(*source, x)
    with repack._optional_repack():
        token = matmul.fast_lane_verify.set(True)
        try:
            with repack._stock_baselines(source, 4) as (_, sample_stock):
                direct = [sample_stock(x[:m]) for m in range(1, 33)]
                mx.eval(*direct)
            inference._PACKING_VERDICTS.get().clear()
            with repack._stock_baselines(source, 4) as (_, sample_stock):
                stock_calls = [0]
                def counted(v):
                    stock_calls[0] += 1
                    return sample_stock(v)
                row_qmm = [0]
                orig_qmm = mx.quantized_matmul
                def counted_qmm(a, *args, **kwargs):
                    if a.dtype == mx.float32 and a.shape[0] == 1:
                        row_qmm[0] += 1
                    return orig_qmm(a, *args, **kwargs)
                monkeypatch.setattr(mx, "quantized_matmul", counted_qmm)
                stock_at = repack._stock_prefix_cache(counted, x, source, 128, 512, 4, 64)
                got = [stock_at(m) for m in range(1, 33)]
                mx.eval(*got)
        finally:
            matmul.fast_lane_verify.reset(token)
    assert stock_calls[0] < 16
    assert row_qmm[0] == 64
    assert inference._NATIVE_ROW_CACHE.get() is None
    for m, (g, d) in enumerate(zip(got, direct, strict=True), 1):
        assert repack._same_bits(g, d), f"mismatch at m={m}"

    # Batched prefill_prepare drops a row whose packed product differs while keeping valid rows.
    tile = repack.RepackedLinear.from_stock(p)
    assert tile is not None
    key = repack.prefill_key(tile, mx.bfloat16)
    monkeypatch.setattr(repack, "_verified", {})
    monkeypatch.setattr(repack, "_checked_until", {})
    wide = mx.random.normal((16, 512), key=mx.random.key(7)).astype(mx.bfloat16)
    repack.prefill_prepare(tile, wide, source)
    clean = repack._verified[key]
    assert clean
    bad_row = next(iter(sorted(clean)))
    orig_prod = repack._prefill_product
    monkeypatch.setattr(repack, "_prefill_product", lambda v, *a, **kw: (
        orig_prod(v, *a, **kw) + 1 if v.shape[0] == bad_row else orig_prod(v, *a, **kw)))
    monkeypatch.setattr(repack, "_verified", {})
    monkeypatch.setattr(repack, "_checked_until", {})
    repack.prefill_prepare(tile, wide, source)
    assert bad_row not in repack._verified[key] and repack._verified[key] == clean - {bad_row}

    # _tile_packed_buckets cuts 28 packed launches to geometry buckets with bit-identical slices.
    buckets = repack._tile_packed_buckets(range(5, 33), x, tile, 0)
    assert len(buckets) <= 8 and sum(len(ms) for ms, _ in buckets) == 28
    for ms, full in buckets:
        for m in ms:
            assert repack._same_bits(full[:m], matmul.lane_packed_qmms(x[:m], [tile.repacked], 64, bits=4, record=False)[0])

    # _calibrate_routes resolves _stock_prefix_cache verdict keys under fast_lane_verify=True (codes_guarded).
    gp = nn.QuantizedLinear(4096, 128, bias=False, bits=3).eval().freeze()
    gp.set_dtype(mx.bfloat16)
    g_src = (gp.weight, gp.scales, gp.biases)
    g_rec = repack.record_pack(g_src, 3, group_size=64)
    mx.eval(*g_src, g_rec)
    with repack._optional_repack():
        verdicts = inference._packing_cache(inference._NAX_QMM_VERIFIED)
        rkey_plain = inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, 15, 128, 4096, 64, 3, mx.bfloat16, False)
        tok = matmul.fast_lane_verify.set(True)
        try:
            rkey_guarded = inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, 15, 128, 4096, 64, 3, mx.bfloat16, False)
        finally:
            matmul.fast_lane_verify.reset(tok)
        assert rkey_guarded != rkey_plain and rkey_guarded[6][1] == "codes_guarded"
        for expected_seen, plain_v, guarded_v in ((set(range(9, 16)), True, False), ({15}, None, True)):
            verdicts.clear()
            if plain_v is not None:
                verdicts[rkey_plain] = plain_v
            verdicts[rkey_guarded] = guarded_v
            seen_9_15 = set()
            with repack._stock_baselines(g_src, 3) as (_, g_stock):
                def tracked(v):
                    if 9 <= len(v) <= 15:
                        seen_9_15.add(len(v))
                    return g_stock(v)
                assert repack._calibrate_routes(g_src, g_rec, 128, 64, 3, False, tracked, 64) is not None
            assert seen_9_15 == expected_seen


@nax_only
def test_repack_batch_cuts_evals_and_handles_partial_record_groups_and_rollback(monkeypatch, tmp_path):
    monkeypatch.setattr(repack, "_CACHE_PATH", tmp_path)
    monkeypatch.setattr(repack, "_READY", {})
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    monkeypatch.setattr(nax, "int8_prefill_min_rows", lambda n, k: 17)

    def qproj(k, n, bits=4, scale=None, bias=None):
        p = nn.QuantizedLinear(k, n, bias=False, bits=bits)
        p.set_dtype(mx.bfloat16)
        for attr, val in (("scales", scale), ("biases", bias)):
            if val is not None:
                setattr(p, attr, mx.full(p[attr].shape, val, mx.bfloat16))
        return p.eval().freeze()

    def build_groups(spec):
        root, items = nn.Module(), []
        for i, members in enumerate(spec):
            layer = nn.Module()
            for name, p in members:
                layer[name] = p
                items.append(p)
            root[f"g{i}"] = layer
        return root.eval().freeze(), items
    counts, orig_flush, orig_eval = [0, 0], repack._RepackBatch.flush, mx.eval
    def tracked_flush(self):
        if not self.units:
            return orig_flush(self)
        counts[0] += 1
        monkeypatch.setattr(mx, "eval", lambda *a, **k: (counts.__setitem__(1, counts[1] + 1), orig_eval(*a, **k))[1])
        try:
            return orig_flush(self)
        finally:
            monkeypatch.setattr(mx, "eval", orig_eval)
    monkeypatch.setattr(repack._RepackBatch, "flush", tracked_flush)
    sample_ref = lambda p, b: repack._fp64(repack._inputs(p["scales"].shape[1] * 64, mx.bfloat16), repack._sample((p["weight"], p["scales"], p["biases"])), b)

    root, projs = build_groups([[("p", qproj(1024, 2048, scale=nax._INT8_BF16_OPERAND_LIMIT * 2 if i == 2 else None))] for i in range(5)])
    fail_ws, orig_agree = {id(projs[0]["weight"]), id(projs[4]["weight"])}, inference._nax_int8_qmm_agree_expr
    with monkeypatch.context() as mp:
        mp.setattr(inference, "_nax_int8_qmm_agree_expr", lambda *a, **k: mx.array(False) if id(a[4]) in fail_ws else orig_agree(*a, **k))
        mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [root], projs))
        repack.repack_target(root)
    assert all(type(p) is repack.RepackedLinear for p in projs) and counts == [1, 1]
    assert [None if vars(p).get("_unsloth_repacked_int8_ready") is None else vars(p)["_unsloth_repacked_int8_ready"][1] for p in projs] == [None, True, False, True, None]

    # Batched tiles reject a projection that misses _verify_error_within regardless of module walk order.
    ce_root, ce_projs = build_groups([[("p", qproj(1024, 2048))] for _ in range(3)])
    ref_mid, orig_buckets = sample_ref(ce_projs[1], 4), repack._accurate_bucket_widths
    with monkeypatch.context() as mp:
        mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [ce_root], ce_projs))
        mp.setattr(repack, "_accurate_bucket_widths",
                   lambda buckets, stocks, ref_arr, dtype: False if np.array_equal(ref_arr, ref_mid) else orig_buckets(buckets, stocks, ref_arr, dtype))
        repack.repack_target(ce_root)
    assert [type(p) is repack.RepackedLinear for p in ce_projs] == [True, False, True]

    rec_half = (False, True, True, True, False, True)
    rec_root, all_rec = build_groups([[(n, qproj(512, o, bits=3, scale=0.125 if rec_half[2 * g + j] else 2**-12, bias=-0.5))
                                       for j, (n, o) in enumerate((("a", 96), ("b", 64)))] for g in range(3)])
    rec_expected = [repack.record_pack((p["weight"], p["scales"], p["biases"]), 3, group_size=64) for p in all_rec]
    mx.eval(*rec_expected)
    rec_refs = [sample_ref(p, 3) for p in all_rec]
    orig_approx, orig_cal, cal_hits, batched, drop_half, cal_fb = repack._record_approx_accurate, repack._calibrate, [0], set(), [], []
    def tracked_approx(*a, **k):
        i = next(idx for idx, r in enumerate(rec_refs) if np.array_equal(a[4], r))
        if counts[0] and i not in cal_fb:
            batched.add(i)
            if a[6] and i % 2 == 1 and not drop_half:
                return drop_half.append(i) or (True, False)
            if i % 2 == 0 and not cal_fb:
                return cal_fb.append(i) or (False, False)
        return orig_approx(*a, **k)
    counts[0] = 0
    with monkeypatch.context() as mp:
        mp.setattr(inference, "_lane_group_fields", lambda _: (("a", "b"),))
        mp.setattr(repack, "_calibrate", lambda *a, **k: (cal_hits.__setitem__(0, cal_hits[0] + 1), orig_cal(*a, **k))[1])
        mp.setattr(repack, "_record_approx_accurate", tracked_approx)
        mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [rec_root], all_rec))
        repack.repack_target(rec_root)
    assert all(type(p) is repack.RepackedRecordLinear for p in all_rec) and counts[0] == 1 and cal_hits[0] == 3
    assert len(batched) == 4 and {i % 2 for i in set(range(6)) - batched} == {0, 1} and len(drop_half) == 1 and len(cal_fb) == 1
    assert all(mx.array_equal(p.repacked, exp).item() for p, exp in zip(all_rec, rec_expected))
    assert all(vars(p)["_repack_profile"].wide[2] == ("spread" if i in drop_half or not rec_half[i] else "half") for i, p in enumerate(all_rec))

    # _stock_baselines releases source refs on exit; mid-enqueue flush with baseline_src is source works alone and grouped.
    w_root, w_projs = build_groups([[("p", qproj(512, 8192, bits=3))] for _ in range(3)])
    w_src = (w_projs[0]["weight"], w_projs[0]["scales"], w_projs[0]["biases"])
    with repack._stock_baselines(w_src, 3) as (_, keep_fn):
        pass
    assert repack._exclusive(w_src) and keep_fn is not None
    del w_src, keep_fn
    w_ref_fail, w_ns, orig_base, counts[0] = sample_ref(w_projs[1], 3), [], repack._stock_baselines, 0
    with monkeypatch.context() as mp:
        mp.setattr(repack, "_REPACK_BATCH_BYTES", 1)
        mp.setattr(repack, "_stock_baselines", lambda src, *a, **k: (w_ns.append(src[1].shape[0]), orig_base(src, *a, **k))[1])
        mp.setattr(repack, "_record_approx_accurate", lambda *a, **k: (False, False) if np.array_equal(a[4], w_ref_fail) else orig_approx(*a, **k))
        mp.setattr(repack, "_calibrate", lambda src, *a, **k: None if src[0] is w_projs[1]["weight"] else orig_cal(src, *a, **k))
        mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [w_root], w_projs))
        repack.repack_target(w_root)
    assert counts[0] == 2 and [type(p) is repack.RepackedRecordLinear for p in w_projs] == [True, False, True] and w_ns == [8192, 8192, 8192]
    mg_root, mg_rec = build_groups([[("a", qproj(512, 96, bits=3)), ("b", qproj(512, 64, bits=3))] for _ in range(2)])
    counts[0] = 0
    with monkeypatch.context() as mp:
        mp.setattr(repack, "_REPACK_BATCH_BYTES", 1)
        mp.setattr(inference, "_lane_group_fields", lambda _: (("a", "b"),))
        mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [mg_root], mg_rec))
        repack.repack_target(mg_root)
    assert counts[0] == 1 and all(type(p) is repack.RepackedRecordLinear for p in mg_rec)
    rb_root, rb_all = build_groups([[("a", qproj(1024, 2048)), ("b", qproj(1024, 2048))] for _ in range(2)])
    orig_install, counts[0] = repack._install_one, 0
    with monkeypatch.context() as mp:
        mp.setattr(inference, "_lane_group_fields", lambda _: (("a", "b"),))
        mp.setattr(inference, "_lane_coverage", lambda *_: (None, None, [rb_root], rb_all))
        mp.setattr(repack, "_install_one", lambda proj, *a, **k: False if proj is rb_all[1] else orig_install(proj, *a, **k))
        repack.repack_target(rb_root)
    assert counts[0] == 1 and [type(p) is repack.RepackedLinear for p in rb_all] == [False, False, True, True]


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_simd_record_readers(bits, dtype, gs, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    k = gs * 13
    with patch.object(nax, "_mlx_kernel_header", return_value=None):
        assert not matmul.simd_record_supported(96, 13, gs, bits, dtype)
    assert matmul.simd_record_supported(96, 13, gs, bits, dtype) == (bits >= 3)
    assert not matmul.simd_record_supported(96, 0, gs, bits, dtype)
    assert not matmul.simd_record_supported(65536, 30000, gs, bits, dtype)
    assert not matmul.simd_record_supported(65536, 16384, 32, 3, dtype)
    source = mx.quantize(mx.random.normal((96, k), key=mx.random.key(bits)).astype(dtype), group_size=gs, bits=bits)
    tile = matmul.simd_record_pack(source, bits, gs)
    assert tile.nbytes == sum(a.nbytes for a in source)
    for a, b in zip(matmul.simd_record_unpack(tile, bits, gs), source, strict=True):
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    x = mx.random.normal((4097, k), key=mx.random.key(17)).astype(dtype)
    ref = x[:2].astype(mx.float32) @ mx.dequantize(source[0], *(a.astype(mx.float32) for a in source[1:]), group_size=gs, bits=bits).T
    for m in (1, 2):
        y, = matmul.simd_record_products(x[:m], [tile], bits, group_size=gs)
        assert mx.allclose(y.astype(mx.float32), ref[:m], atol=0.001, rtol=0.004 if dtype == mx.bfloat16 else 0.0005).item()
    for m in range(3, 33):
        y, = matmul.simd_record_products(x[:m], [tile], bits, group_size=gs)
        assert mx.array_equal(y.view(mx.uint16), matmul.lane_qmm(x[:m], *source, gs, bits).view(mx.uint16)).item()
    assert mx.array_equal(matmul.simd_record_products(x[:3], [tile], bits, group_size=gs)[0],
                          matmul.simd_record_products(x[:4], [tile], bits, group_size=gs)[0][:3]).item()
    assert mx.array_equal(matmul.simd_record_unpack(tile, bits, gs, dense=True)[0], mx.dequantize(*source, group_size=gs, bits=bits)).item()
    wide = bits == 3 and gs == 32
    copies = 96 if wide else 48
    tiled = mx.tile(tile, (copies,) + (1,) * (tile.ndim - 1))
    if gs >= 64 and matmul.lane_qmm_available():
        expected = matmul.simd_record_prefill(x[:128], tiled, bits, gs)
        launch = Mock(wraps=matmul._record_tile(matmul._LaneRecord(bits, gs)))
        with patch.object(matmul, "_record_tile", return_value=launch):
            for m in (65, 96):
                actual = matmul.simd_record_prefill(x[:m], tiled, bits, gs)
                assert launch.call_args.kwargs["grid"] == (128 * (len(tiled) // 32) * 3, 1, 1)
                assert mx.array_equal(actual.view(mx.uint16), expected[:m].view(mx.uint16)).item()
    for m in ((3, 4, 8, 19) if wide else (8, 19)):
        with patch.object(matmul, "_lane_simd_kernel", wraps=matmul._lane_simd_kernel) as launch:
            actual, = matmul.simd_record_products(x[:m], [tiled], bits, group_size=gs)
            if m <= 4:
                assert launch.call_args.args[8].columns == 4
        expected = matmul.lane_qmm(x[:m], *(mx.tile(a, (copies, 1)) for a in source), gs, bits)
        assert mx.array_equal(actual, expected).item()
    split = matmul.simd_record_prefill(x[:33], tile, bits, gs).astype(mx.float32)
    stock = mx.quantized_matmul(x[:33], *source, group_size=gs, bits=bits).astype(mx.float32)
    assert mx.allclose(split, stock, atol=0.0001, rtol=0.008 if dtype == mx.bfloat16 else 0.001).item()
    for m, n in ((4096, 64), (4097, 96), (4097, 64)):
        stock = mx.quantized_matmul(x[:m], *(a[:n] for a in source), transpose=True, group_size=gs, bits=bits)
        actual = matmul.simd_record_prefill(x[:m], tile[:n], bits, gs)
        if matmul.simd_qmm_available():
            assert mx.array_equal(actual, stock).item()
        else:
            w = mx.dequantize(*source, group_size=gs, bits=bits).astype(mx.float32)
            ref = x[:m].astype(mx.float32) @ w[:n].T
            errors = [mx.mean(mx.abs(y.astype(mx.float32) - ref)) for y in (actual, stock)]
            assert errors[0].item() <= 1.01 * errors[1].item()
            assert mx.allclose(actual.astype(mx.float32), stock.astype(mx.float32), atol=0.0002,
                               rtol=0.008 if dtype == mx.bfloat16 else 0.001).item()


def test_simd_records_stay_stock_without_lane_support(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    monkeypatch.setattr(matmul, "lane_qmm_available", lambda: False)
    root = nn.Module()
    root.proj = _qlinear(512, 96, bits=5, freeze=True)
    repack.repack_target(root.eval())
    assert "_unsloth_repack_done" not in vars(root)
    assert type(root.proj) is nn.QuantizedLinear


def test_grouped_simd_records_preserve_input_gradients(monkeypatch):
    x = mx.random.normal((1, 8, 512), key=mx.random.key(3)).astype(mx.bfloat16)
    layers = [_qlinear(512, 96, bits=5, freeze=True) for _ in range(2)]
    records = [repack._RecordSnapshot(matmul.simd_record_pack((p.weight, p.scales, p.biases), 5),
                                      (96, 512, x.dtype), 5, repack._SIMD_PROFILE) for p in layers]
    monkeypatch.setattr(repack, "_live", {0: True})
    monkeypatch.setattr(repack, "read_record", records.__getitem__)

    def loss(v):
        pair = inference._lane_projections((0, 1), v, ())
        return (pair[0] - pair[1]).sum()

    expected = mx.grad(lambda v: (layers[0](v) - layers[1](v)).sum())(x)
    assert mx.array_equal(mx.grad(loss)(x), expected).item()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_simd_record_target(monkeypatch, tmp_path, dtype, gs):
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    from weakref import ref
    root = nn.Module()
    root.parts = [_qlinear(512, 96, bits=5, group_size=gs, dtype=dtype, freeze=True) for _ in range(4)]
    root.lm_head = _qlinear(512, 96, freeze=True)
    root.admitted = [_qlinear(512, 96, bits=b, group_size=gs, dtype=dtype, freeze=True) for b in (3, 4, 6)]
    root.admitted.append(_qlinear(512, 1088, bits=5, group_size=gs, dtype=dtype, freeze=True))
    root.refused = [_qlinear(512, 96, bits=2, group_size=gs, freeze=True)]
    root.refused.extend([_qlinear(512, 88, freeze=True), _qlinear(512, 96, dtype=mx.float32, freeze=True)])
    root.eval()
    mx.eval(root.parameters())
    covered = [*root.admitted, *root.parts, *root.refused, root.lm_head]
    monkeypatch.setattr(inference, "_lane_coverage", lambda *_: (None, object(), [root], covered))
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 4)
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising=False)
    repack.repack_target(root)
    assert all(type(p) is nn.QuantizedLinear for p in covered)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    with patch.object(root, "_batch_invariant_decode", create=True):
        repack.repack_target(root)
        assert all(type(p) is nn.QuantizedLinear for p in covered)
    vars(root).pop("_unsloth_repack_done")
    with patch.object(inference, "_LANE_LOW_ROWS", 5):
        repack.repack_target(root)
        assert all(type(p) is nn.QuantizedLinear for p in covered)
    vars(root).pop("_unsloth_repack_done")
    root.lora_a = root.lora_b = mx.zeros(1)
    assert not repack._target_repackable(root)
    del root["lora_a"], root["lora_b"]
    assert repack._target_repackable(root)
    copies = [np.array(p.weight) for p in root.parts]
    pack = matmul.simd_record_pack
    def fail_second(source, bits, gs):
        if repack.holds_repacked(root):
            raise RuntimeError("failed conversion")
        return pack(source, bits, gs)
    with patch.object(matmul, "simd_record_pack", fail_second), pytest.raises(RuntimeError, match="failed conversion"):
        repack.repack_target(root)
    assert all(type(p) is nn.QuantizedLinear for p in covered)
    started, entered, release = Event(), Event(), Event()
    def overlap(first, *args):
        if first:
            started.set()
            assert entered.wait(30)
        else:
            entered.set()
            assert release.wait(30)
        assert all(repack.simd_record(p) for p in root.parts)
        raise RuntimeError("trial")
    with patch.object(speculative, "_build_pinned", overlap), ThreadPoolExecutor(2) as pool:
        first = pool.submit(speculative._built, True, None, root, fast_verify=True)
        assert started.wait(30)
        second = pool.submit(speculative._built, False, None, root, fast_verify=True)
        try:
            with pytest.raises(RuntimeError, match="trial"):
                first.result()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="trial"):
            second.result()
    assert all(type(p) is nn.QuantizedLinear for p in covered)
    with monkeypatch.context() as mp:
        mp.delenv("UNSLOTH_MLX_FAST_VERIFY")
        with inference.inference_scopes(root, call=(), fast_verify=True):
            with patch.object(speculative, "_build_pinned", side_effect=RuntimeError("trial")), pytest.raises(RuntimeError, match="trial"):
                speculative._built(None, None, root, fast_verify=True)
            assert all(repack.simd_record(p) for p in root.parts)
        assert all(type(p) is nn.QuantizedLinear for p in covered)
        assert not inference.fast_verify_requested(root)
    old = [ref(p.weight) for p in root.parts]
    assert np.array_equal(root.parts[0].weight, copies[0])
    held = root.parts[-1].weight
    assert inference.pin_fast_verify(root, True)
    assert all(repack.simd_record(p) for p in (*root.admitted, *root.parts[:-1]))
    assert all(type(p) is nn.QuantizedLinear for p in (*root.refused, root.lm_head)) and held is root.parts[-1].weight
    assert all(r() is None for r in old[:-1])
    x = mx.random.normal((3, 8, 512), key=mx.random.key(33)).astype(dtype)
    pair = inference._lane_projections(root.parts[:2], x, inference._resolved_bindings(inference._NAX_QMM_CONTRACT))
    for i, p in enumerate(root.parts[:2]):
        assert np.array_equal(p.weight, copies[i])
        ref_y = matmul.lane_qmm(x.reshape(24, 512), *p.borrow(), gs, 5).reshape(3, 8, 96)
        assert mx.array_equal(pair[i], ref_y).item() and mx.array_equal(p(x), ref_y).item()
    from mlx_vlm.speculative.ops.linear import _target_verify_quantized_linear
    with patch.object(matmul, "simd_record_unpack", side_effect=AssertionError):
        assert mx.array_equal(_target_verify_quantized_linear(p, x), p(x)).item()
        mixed = p(x.astype(mx.float32))
        assert mixed.dtype == mx.float32 and mixed.shape == (3, 8, 96)
        pair = inference._lane_projections(root.parts[:2], x[:1, :1], inference._resolved_bindings(inference._NAX_QMM_CONTRACT))
        for i in range(2):
            assert mx.array_equal(pair[i], root.parts[i](x[:1, :1])).item()
    assert mx.allclose(mixed, mx.quantized_matmul(x.astype(mx.float32), *p.borrow(), group_size=gs, bits=5), atol=0.001).item()
    with patch.object(inference._VERIFY_STATE, "lane_low", True, create=True):
        for layer in (*root.admitted, p):
            steps = mx.concatenate([layer(row[None]) for row in x[0, :4]])
            for width in (3, 4):
                assert mx.array_equal(layer(x[0, :width]), steps[:width]).item()
    batch = mx.tile(x[:1], (5, 1, 1))
    with patch.object(inference, "_LANE_LOW_ROWS", 0), patch.object(matmul, "_record_vector", side_effect=AssertionError):
        for m in (1, 2, 40):
            z = batch.reshape(40, 512)[:m]
            expected = matmul.lane_qmm(z[:32], *p.borrow(), gs, 5)
            if m > 32:
                expected = mx.concatenate([expected, matmul.lane_qmm(z[32:], *p.borrow(), gs, 5)])
            assert mx.array_equal(p(batch if m > 32 else z).reshape(m, 96), expected).item()
    source = p, repack.capture_source(p)
    rest = ane._remainder(source, columns=128)
    short = mx.tile(x[0], (9, 1))
    with patch.object(matmul, "simd_record_unpack", side_effect=AssertionError):
        y = rest(short[:, 128:], p.repacked)
    suffix = p.weight[:, 20:], p.scales[:, 128 // gs:], p.biases[:, 128 // gs:]
    tile = matmul.simd_record_pack(suffix, 5, gs)
    assert mx.array_equal(y, matmul.simd_record_prefill(short[:, 128:], tile, 5, gs)).item()
    stock = mx.quantized_matmul(short[:, 128:], *suffix, group_size=gs, bits=5)
    assert mx.allclose(y, stock, atol=0.0001, rtol=0.008 if dtype == mx.bfloat16 else 0.001).item()
    other = mx.float16 if dtype == mx.bfloat16 else mx.bfloat16
    activations = short[:, 128:].astype(other)
    with patch.object(matmul, "simd_record_unpack", side_effect=AssertionError):
        actual = rest(activations, p.repacked)
    expected = mx.quantized_matmul(activations, *suffix, group_size=gs, bits=5)
    assert actual.dtype == expected.dtype == mx.float32
    assert mx.allclose(actual, expected, atol=0.0001).item()
    opposite = matmul.simd_record_pack((suffix[0], suffix[1].astype(other), suffix[2].astype(other)), 5, gs)
    with pytest.raises(ValueError, match="dtype"):
        matmul.simd_record_products(short[:1, 128:], [tile, opposite], 5, group_size=gs)
    assert mx.array_equal(ane._dequantized(source, slice(32, 80), slice(64, 448)),
                          mx.dequantize(*p.borrow(), group_size=gs, bits=5)[32:80, 64:448]).item()
    if dtype == mx.bfloat16:
        residual = mx.ones((1, 8, 96), dtype=x.dtype)
        assert inference._dense_simd_down(x[:1], x[1:2], residual[:, :1], repack.read_record(p), bits=5) is None
        assert mx.array_equal(inference._dense_simd_down(x[:1], x[1:2], residual, repack.read_record(p), bits=5),
                              inference._dense_simd_down(x[:1], x[1:2], residual, p.borrow(), bits=5)).item()
    with patch.object(matmul, "simd_record_unpack", side_effect=AssertionError):
        y = p(short)
    stock = mx.quantized_matmul(short, *p.borrow(), group_size=gs, bits=5)
    assert mx.allclose(y, stock, atol=0.0001, rtol=0.008 if dtype == mx.bfloat16 else 0.001).item()
    grad = mx.grad(lambda v: p(v).sum())(x)
    assert mx.array_equal(grad, mx.grad(lambda v: mx.quantized_matmul(v, *p.borrow(), group_size=gs, bits=5).sum())(x)).item()
    prompt = mx.tile(x[0], (512, 1))
    with patch.object(matmul, "simd_record_unpack", side_effect=AssertionError):
        actual = p(prompt)
    stock = mx.quantized_matmul(prompt, *p.borrow(), group_size=gs, bits=5)
    assert mx.allclose(actual, stock, atol=0.0001, rtol=0.008 if dtype == mx.bfloat16 else 0.001).item()
    assert inference.prefill_route(p, 64) == inference.prefill_route(p, 4096) == "compact"
    wide = root.admitted[-1]
    assert matmul.record_prefill_grid(1023, 1088, gs) is None
    assert matmul.record_prefill_grid(1024, 96, gs) is None
    assert matmul.record_prefill_grid(1024, 1 << 26, gs) is None
    if gs >= 64:
        assert matmul.record_prefill_grid(1024, 1088, gs) == (128 * 17 * 16, 1, 1)
        rows = mx.random.normal((1115, 512), key=mx.random.key(7)).astype(dtype)
        with patch.object(matmul, "record_prefill_grid", return_value=None):
            expected = wide(rows)
        launch = Mock(wraps=matmul._record_tile(matmul._LaneRecord(5, gs)))
        with inference.dense_prefill_linear(root), patch.object(matmul, "_record_tile", return_value=launch), \
                patch.object(matmul, "simd_record_unpack", side_effect=AssertionError):
            route = "dense" if inference._dense_prefill_serves() else "compact"
            assert inference.prefill_route(wide, len(rows)) == route
            assert mx.array_equal(wide(rows).view(mx.uint16), expected.view(mx.uint16)).item()
            assert launch.call_args.kwargs["grid"] == (128 * 17 * 18, 1, 1)
    else:
        assert matmul.record_prefill_grid(1024, 1088, gs) is None
    with inference.dense_prefill_linear(root), patch.object(matmul, "simd_record_unpack", wraps=matmul.simd_record_unpack) as unpack:
        assert inference.prefill_route(p, 64) == inference.prefill_route(p, 4096) == "compact"
        dense = p(mx.tile(prompt, (3, 1)))
        if inference._dense_prefill_serves():
            assert unpack.call_args.kwargs["dense"]
            family = (96, 512, 5, gs, "affine", dtype, mx.uint32, dtype, dtype)
            with patch.dict(inference._DENSE_QMM_VERIFIED, {family: False}):
                assert inference.prefill_route(p, 12288) == "compact"
                p(mx.tile(prompt, (3, 1)))
                unpack.assert_called_once()
        else:
            unpack.assert_not_called()
    assert mx.array_equal(dense, mx.tile(actual, (3, 1))).item()
    root.parts[0].train()
    assert type(root.parts[0]) is nn.QuantizedLinear
    root.parts[1].save_weights(str(tmp_path / "part.safetensors"))
    assert np.array_equal(mx.load(str(tmp_path / "part.safetensors"))["weight"], copies[1])
    vars(root).pop(inference._FAST_VERIFY_PIN)
    assert not inference.pin_fast_verify(root, False)
    for index, part in enumerate(root.parts):
        assert type(part) is nn.QuantizedLinear, index
        np.testing.assert_array_equal(np.array(part.weight), copies[index], err_msg=str(index))


@pytest.mark.parametrize("bits,group_size", [(4, 64), (4, 32), (4, 128), (8, 64)])
def test_packed_target_never_unpacks_at_one_to_eight_rows(bits, group_size):
    mx.random.seed(0)
    p = _qlinear(1024, 512, bits=bits, group_size=group_size, freeze=True)
    x = (mx.random.normal((8, 1024), key=mx.random.key(41)) * 0.5).astype(mx.bfloat16)
    stock4 = p(x[:4][None])
    mx.eval(stock4)
    tile = matmul.lane_pack(p.weight, p.scales, p.biases, group_size, bits=bits)
    q = repack.RepackedLinear(tile, mx.bfloat16, p.get("bias"), group_size=group_size, bits=bits)
    q._adopt_target(p)
    vars(p)["_unsloth_repacked_target"] = True
    try:
        mx.eval(p(x[:4][None]))
        with patch.object(repack.RepackedAffineProjection, "borrow", side_effect=AssertionError("unpacked")):
            outs = {rows: p(x[:rows][None]) for rows in range(1, 9)}
            mx.eval(outs)
        assert mx.allclose(outs[4], stock4, atol=0.05, rtol=0.02).item()
    finally:
        repack._restore(p)


def test_simd_prefill_launch_geometry(monkeypatch):
    dt = mx.bfloat16
    launch = Mock(return_value=[mx.zeros((1,), dt)])
    monkeypatch.setattr(matmul, "_record_tile", lambda layout: launch)
    for m, n, bm, bn in ((65, 4096, 32, 32), (2048, 256, 32, 32), (2049, 256, 64, 64)):
        matmul.simd_record_prefill(mx.zeros((m, 64), dt), mx.zeros((n, 9), mx.uint32), 4)
        args = launch.call_args.kwargs
        template = dict(args["template"])
        assert (template["BM"], template["BN"]) == (bm, bn)
        assert args["grid"] == (128 * (n // bn) * -(-m // bm), 1, 1)


def test_simd_wide_warmup_per_format(monkeypatch):
    dt = mx.bfloat16
    monkeypatch.setattr(matmul, "_RECORD_WIDE_READY", set())
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *a, args: args == ((4, 64, "bfloat16"),))
    launch = Mock(return_value=[mx.zeros((1,), dt)])
    monkeypatch.setattr(matmul, "_record_wide_tile", lambda layout: launch)
    matmul.compile_simd_record_wides([(4, 64, dt), (5, 64, dt)])
    assert matmul._RECORD_WIDE_READY == {(4, 64, dt)}
    for bits in (4, 5):
        assert matmul._simd_record_plan(2048, 4096, 1024, bits, 64, dt, dt)[0] == (bits == 4)
    matmul._RECORD_WIDE_READY.clear()
    launch.side_effect = RuntimeError("unsupported kernel")
    assert not matmul.compile_simd_record_wide(4, 64, dt)
    launch.side_effect = RuntimeError("[METAL] Command buffer execution failed: Internal Error")
    with pytest.raises(RuntimeError, match="Command buffer execution failed"):
        matmul.compile_simd_record_wide(4, 64, dt)


lane_only = pytest.mark.skipif(not matmul.lane_qmm_available(), reason="requires Apple GPU SIMD matrices")


@lane_only
def test_simd_record_small_prefill_grid(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    dtype = mx.bfloat16
    x = mx.random.normal((2049, 1024), key=mx.random.key(1)).astype(dtype)
    w = mx.random.normal((256, 1024), key=mx.random.key(2)).astype(dtype)
    source = mx.quantize(w, group_size=64, bits=5)
    tile = matmul.simd_record_pack(source, 5)
    kernel = matmul._record_tile(matmul._LaneRecord(5, 64))
    for rows, size, groups in ((1115, 32, 8 * 35), (2048, 32, 8 * 64), (2049, 64, 4 * 33)):
        def checked(**args):
            assert args["grid"] == (128 * groups, 1, 1)
            assert dict(args["template"])["BM"] == dict(args["template"])["BN"] == size
            return kernel(**args)

        with patch.object(matmul, "_record_tile", return_value=checked):
            actual = matmul.simd_record_prefill(x[:rows], tile, 5)
        with patch.object(matmul, "record_prefill_grid", return_value=None):
            expected = matmul.simd_record_prefill(x[:rows], tile, 5)
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()


@lane_only
@pytest.mark.parametrize("bits,gs,dtype", [(4, 64, mx.bfloat16), (5, 128, mx.float16)])
def test_simd_record_partial_row_tiles(bits, gs, dtype):
    x = mx.random.normal((1280, 512), key=mx.random.key(3)).astype(dtype)
    w = mx.random.normal((576, 512), key=mx.random.key(4)).astype(dtype)
    tile = matmul.simd_record_pack(mx.quantize(w, group_size=gs, bits=bits), bits, gs)
    full = matmul.simd_record_prefill(x, tile, bits, gs)
    for rows in (1025, 1056, 1057, 1115, 1183, 1248, 1279):
        partial = matmul.simd_record_prefill(x[:rows], tile, bits, gs)
        assert mx.array_equal(partial.view(mx.uint16), full[:rows].view(mx.uint16)).item()


@lane_only
@pytest.mark.parametrize("bits,gs,dtype", [(4, 64, mx.bfloat16), (5, 128, mx.float16)])
def test_simd_record_wide_prefill_tile(bits, gs, dtype, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    matmul._RECORD_WIDE_READY.discard((bits, gs, dtype))
    wide_ok = matmul.compile_simd_record_wide(bits, gs, dtype)
    assert wide_ok or nax._nax_gpu() or int(platform.mac_ver()[0].split(".")[0]) < 26
    x = mx.random.normal((1152, 384), key=mx.random.key(5)).astype(dtype)
    tile = matmul.simd_record_pack(mx.quantize(mx.random.normal((1536, 384), key=mx.random.key(6)).astype(dtype), group_size=gs, bits=bits), bits, gs)
    with patch.object(matmul, "record_prefill_grid", return_value=None):
        ref, ref_tail = matmul.simd_record_prefill(x, tile, bits, gs), matmul.simd_record_prefill(x[:1081, 128:], tile, bits, gs)
    base_k = matmul._record_tile(matmul._LaneRecord(bits, gs))
    wide_k = matmul._record_wide_tile(matmul._LaneRecord(bits, gs)) if wide_ok else None
    b_calls, w_calls = [], []
    w_patch = dict(return_value=lambda **kw: (w_calls.append(kw), wide_k(**kw))[1]) if wide_ok else dict(side_effect=AssertionError)
    with patch.object(matmul, "_record_tile", return_value=lambda **kw: (b_calls.append(kw), base_k(**kw))[1]), \
            patch.object(matmul, "_record_wide_tile", **w_patch), patch.object(nax, "kernel_probe_passed", side_effect=AssertionError):
        assert mx.array_equal(matmul.simd_record_prefill(x[:1024], tile[:1472], bits, gs).view(mx.uint16), ref[:1024, :1472].view(mx.uint16)).item()
        assert dict(b_calls[-1]["template"])["BM"] == 64 and not w_calls
        for rows in (1056, 1069, 1081, 1115, 1137):
            out = matmul.simd_record_prefill(x[:rows], tile, bits, gs)
            assert mx.array_equal(out.view(mx.uint16), ref[:rows].view(mx.uint16)).item()
            if wide_ok:
                assert w_calls[-1]["grid"] == (128 * 24 * -(-rows // 96), 1, 1) and len(b_calls) == 1
            else:
                assert dict(b_calls[-1]["template"])["BM"] == 64 and b_calls[-1]["grid"] == (128 * 24 * -(-rows // 64), 1, 1)
        assert mx.array_equal(matmul.simd_record_prefill(x[:1081, 128:], tile, bits, gs).view(mx.uint16), ref_tail.view(mx.uint16)).item()


@lane_only
def test_simd_record_wide_probe_fallback_and_load_warmup(monkeypatch):
    import io
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    dt = mx.bfloat16
    with pytest.raises(RuntimeError):
        mx.eval(matmul._record_tile(matmul._LaneRecord(4, 64))(
            inputs=[mx.zeros((96, 64), dt), mx.zeros((64, 9), mx.uint32)], template=[("T", dt), ("X", dt), ("U", dt), ("BM", 96), ("BN", 64)],
            grid=(128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(96, 64)], output_dtypes=[dt])[0])
    with patch.object(matmul, "_record_wide_tile", return_value=lambda **kw: [mx.zeros(kw["output_shapes"][0], dt)]), pytest.raises(AssertionError):
        matmul.probe_simd_record_wide(4, 64, "bfloat16")
    x, orig_p = mx.random.normal((2048, 384), key=mx.random.key(9)).astype(dt), nax.kernel_probe_passed
    for decline in (True, False):
        root = nn.Module()
        root.layers = [_qlinear(384, n, bits=b, group_size=64, dtype=dt, freeze=True) for b, n in ((4, 1536), (5, 1088), (6, 256))]
        root.eval()
        mx.eval(root.parameters())
        p0 = root.layers[0]
        ref0 = mx.quantized_matmul(x[:1024], p0.weight, p0.scales, p0.biases, transpose=True, group_size=64, bits=4)
        with patch.object(matmul, "record_prefill_grid", return_value=None):
            exact0 = matmul.simd_record_prefill(x[:1024], matmul.simd_record_pack((p0.weight, p0.scales, p0.biases), 4, 64), 4, 64)
        mx.eval(ref0, exact0)
        monkeypatch.setattr(inference, "_lane_coverage", lambda *_: (None, object(), [root], list(root.layers)))
        matmul._RECORD_WIDE_READY.clear()
        matmul._compile_record_tile.cache_clear()
        orig_b, orig_w, seen = matmul._record_tile, matmul._record_wide_tile, []
        def wrap(fn, tag):
            return lambda layout: (k := fn(layout)) and (lambda **kw: (seen.append(((tag, layout, tuple(kw["template"]), tuple((a.dtype, a.ndim == 0, a.size < 8) for a in kw["inputs"]), tuple(kw["output_dtypes"])), (r := k(**kw))[0])), r)[1])
        with patch.object(matmul, "_record_tile", side_effect=wrap(orig_b, "base")), patch.object(matmul, "_record_wide_tile", side_effect=wrap(orig_w, "wide")):
            with patch.object(nax, "kernel_probe_passed", side_effect=lambda k, *a, **kw: False if k == matmul.RECORD_WIDE_PROBE_KEY and decline else orig_p(k, *a, **kw)):
                repack.repack_target(root)
            warmed = {sig for sig, arr in seen if (buf := io.StringIO(), mx.export_to_dot(buf, arr)) and "shape=rectangle" not in buf.getvalue()}
            seen.clear()
            with patch.object(nax, "kernel_probe_passed", side_effect=AssertionError):
                outs = [p(x[:m]) for m in (1024, 2048) for p in root.layers]
                mx.eval(*outs)
            assert seen and {sig for sig, _ in seen} <= warmed
            if decline:
                assert not matmul._RECORD_WIDE_READY
            assert any(s[0] == "wide" for s, _ in seen) == any(
                (b, 64, dt) in matmul._RECORD_WIDE_READY for b in (4, 5)
            )
            assert mx.array_equal(outs[0].view(mx.uint16), exact0.view(mx.uint16)).item() and mx.allclose(outs[0].astype(mx.float32), ref0.astype(mx.float32), atol=2e-4, rtol=8e-3).item()


@lane_only
def test_simd_record_tail_compiles_at_packing(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    matmul._compile_record_tile.cache_clear()
    for dtype, bits in ((mx.float16, 5), (mx.bfloat16, 4)):
        p = _qlinear(512, 4096, bits=bits, dtype=dtype, freeze=True)
        owners = Counter(map(id, p.values()))
        launch = Mock(wraps=matmul._record_tile(matmul._LaneRecord(bits, 64)))
        with patch.object(matmul, "_record_tile", return_value=launch):
            _, record = repack._prepare_one(p, owners, head=False)
            warm = launch.call_args.kwargs["template"]
            matmul.simd_record_prefill(mx.zeros((87, 512), dtype), record.repacked, bits)
            assert launch.call_count == 2 and warm == launch.call_args.kwargs["template"]


def test_draft_restore_retries_after_packing_and_rollback_oom(monkeypatch):
    target, draft, layer = nn.Module().eval(), nn.Module(), nn.Module()
    layer.self_attn, layer.mlp = nn.Module(), nn.Module()
    p = layer.self_attn.o_proj = _qlinear(64, 32, freeze=True)
    draft.layers = [layer]
    draft.eval().freeze()
    stock = tuple(mx.array(p[f]) for f in repack.STOCK_FIELDS)
    mx.eval(*stock)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    monkeypatch.setattr(matmul, "lane_qmm_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *a: True)
    monkeypatch.setattr(repack, "verify_compatible", lambda: True)
    monkeypatch.setattr(repack, "install_verify", lambda: True)
    monkeypatch.setattr(matmul, "simd_record_supported", lambda *a: True)
    monkeypatch.setattr(matmul, "simd_record_pack", lambda *a: mx.zeros((32, 9), mx.uint32))
    monkeypatch.setattr(repack, "_warm_simd_prefill", Mock(side_effect=MemoryError))
    unpack = Mock(side_effect=[MemoryError(), stock])
    monkeypatch.setattr(matmul, "simd_record_unpack", unpack)
    repack._repack_draft_simd(draft, target)
    assert unpack.call_count == 1 and repack.simd_record(p)
    assert not inference.pin_fast_verify(target, False)
    assert unpack.call_count == 2 and type(p) is nn.QuantizedLinear
    assert all(mx.array_equal(p[f], a).item() for f, a in zip(repack.STOCK_FIELDS, stock))


def test_merged_draft_save_restores_shared_target_projection(monkeypatch, tmp_path):
    target, draft = nn.Module().eval(), nn.Module().eval()
    p = draft.o_proj = target.o_proj = _qlinear(64, 32, freeze=True)
    stock = tuple(mx.array(p[f]) for f in repack.STOCK_FIELDS)
    mx.eval(*stock)
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    monkeypatch.setattr(repack, "install_verify", lambda: True)
    monkeypatch.setattr(matmul, "simd_record_supported", lambda *a: True)
    monkeypatch.setattr(matmul, "simd_record_pack", lambda *a: mx.zeros((32, 9), mx.uint32))
    monkeypatch.setattr(matmul, "simd_record_unpack", lambda *a: stock)
    assert repack._repack_one(p, Counter(map(id, p.values())), head=False)
    repack._register_repacked_draft(draft, target)
    repack.restore_model(draft)
    assert repack.simd_record(target.o_proj)
    utils.save_merged_model(draft, SimpleNamespace(save_pretrained=lambda path: None), tmp_path)
    saved = mx.load(str(tmp_path / "model.safetensors"))
    assert set(saved) == {f"o_proj.{name}" for name in repack.STOCK_FIELDS}
    assert all(mx.array_equal(saved[f"o_proj.{f}"], a).item() for f, a in zip(repack.STOCK_FIELDS, stock))


def _simd_draft_fixture(bits=4, gs=64, dtype=mx.bfloat16, *, k=256, n_q=128, n_kv=64, n_ff=128, layers=2):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    draft = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(draft)
    draft.layers = []
    for _ in range(layers):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = _qlinear(k, n_q, bits=bits, group_size=gs, dtype=dtype, freeze=True)
        layer.self_attn.k_proj = _qlinear(k, n_kv, bits=bits, group_size=gs, dtype=dtype, freeze=True)
        layer.self_attn.v_proj = _qlinear(k, n_kv, bits=bits, group_size=gs, dtype=dtype, freeze=True)
        layer.self_attn.o_proj = _qlinear(n_q, k, bits=bits, group_size=gs, dtype=dtype, freeze=True)
        layer.mlp = nn.Module()
        layer.mlp.gate_proj = _qlinear(k, n_ff, bits=bits, group_size=gs, dtype=dtype, freeze=True)
        layer.mlp.up_proj = _qlinear(k, n_ff, bits=bits, group_size=gs, dtype=dtype, freeze=True)
        layer.mlp.down_proj = _qlinear(n_ff, k, bits=bits, group_size=gs, dtype=dtype, freeze=True)
        draft.layers.append(layer)
    draft.eval().freeze()
    mx.eval(draft.parameters())
    return draft


def _draft_projs(draft):
    return tuple(
        p for layer in draft.layers for p in (
            layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
            layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj,
        )
    )


@lane_only
@pytest.mark.parametrize("bits", [3, 4, 5, 6, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_simd_record_drafter_formats(bits, dtype, gs, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    k, n_q, n_ff = gs * 4, gs * 2, gs * 2
    draft = _simd_draft_fixture(bits=bits, gs=gs, dtype=dtype, k=k, n_q=n_q, n_kv=64, n_ff=n_ff, layers=2)
    projs = _draft_projs(draft)
    layer = draft.layers[1]
    snap = [tuple(np.array(p[f].view(mx.uint8)) for f in repack.STOCK_FIELDS) for p in projs]
    x = mx.random.normal((40, k), key=mx.random.key(bits * 100 + gs)).astype(dtype)
    qkv = (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj)
    expected_single = {m: matmul.lane_qmm(x[:m], *(layer.mlp.gate_proj[f] for f in repack.STOCK_FIELDS), gs, bits)
                       for m in (1, 2, 3, 4, 7, 8, 15, 16, 32)}
    expected_joined = {m: matmul.lane_qmms(x[:m], [tuple(p[f] for f in repack.STOCK_FIELDS) for p in qkv], gs, bits)
                       for m in (1, 2, 4, 8, 16)}
    expected_tail = mx.concatenate([
        matmul.lane_qmm(x[:32], *(layer.mlp.gate_proj[f] for f in repack.STOCK_FIELDS), gs, bits),
        matmul.lane_qmm(x[32:33], *(layer.mlp.gate_proj[f] for f in repack.STOCK_FIELDS), gs, bits),
    ])
    expected_mlp16 = None
    if (bits, gs, dtype) == (4, 64, mx.bfloat16):
        sums = matmul._lane_sums_launch(16, k, 64, dtype, paired=True)(inputs=[x[:16]])[0]
        launch = matmul._lane_simd_launch(16, (n_ff,), k, 64, 4, dtype, dtype, k // 64, None, input_sums=True)
        g16, u16 = (launch(inputs=[x[:16], *(p[f] for f in repack.STOCK_FIELDS), sums])[0][None]
                    for p in (layer.mlp.gate_proj, layer.mlp.up_proj))
        d16 = matmul.lane_qmm((g16 + u16)[0], *(layer.mlp.down_proj[f] for f in repack.STOCK_FIELDS), 64, 4)[None]
        expected_mlp16 = (g16, u16, d16)
    mx.eval(*expected_single.values(), *[y for ys in expected_joined.values() for y in ys], expected_tail,
            *(expected_mlp16 or ()))
    target = nn.Module().eval()
    repack.repack_draft(draft, target)
    assert all(repack.simd_record(p) for p in projs)
    with patch.object(inference._VERIFY_STATE, "lane_low", True, create=True), \
            patch.object(matmul, "_record_vector", side_effect=AssertionError):
        for m, ref_y in expected_single.items():
            got = layer.mlp.gate_proj(x[:m])
            assert mx.array_equal(got.view(mx.uint16), ref_y.view(mx.uint16)).item(), (bits, dtype, gs, m)
        for m, ref_ys in expected_joined.items():
            x3 = x[:m][None]
            ctx = (patch.object(inference._VERIFY_STATE, "dense_simd_norm",
                                (x3, (mx.zeros((1, 1, 1), dtype), mx.zeros((1, 1), mx.float32)),
                                 (gs, inference._dense_simd_half(gs, bits))), create=True)
                   if m == 8 and dtype == mx.bfloat16 else patch.object(inference._VERIFY_STATE, "dense_simd_norm", None, create=True))
            with ctx:
                got = inference._lane_projections(qkv, x3, inference._lane_bindings())
            assert len(got) == 3
            for i, ref_y in enumerate(ref_ys):
                assert mx.array_equal(got[i][0].view(mx.uint16), ref_y.view(mx.uint16)).item(), (bits, dtype, gs, m, i)
        tail = layer.mlp.gate_proj(x[:33].reshape(3, 11, k)).reshape(33, n_ff)
        assert mx.array_equal(tail.view(mx.uint16), expected_tail.view(mx.uint16)).item()
        if expected_mlp16 is not None:
            def run_mlp(v):
                g, u = layer.mlp.gate_proj(v), layer.mlp.up_proj(v)
                return g, u, layer.mlp.down_proj(g + u)
            with patch.object(matmul, "_lane_sums_launch", wraps=matmul._lane_sums_launch) as sums_launch:
                got_triple = inference._draft_mlp(run_mlp, x[:16][None])
                assert sums_launch.call_count == 1
            for got, ref_y in zip(got_triple, expected_mlp16, strict=True):
                assert mx.array_equal(got.view(mx.uint16), ref_y.view(mx.uint16)).item()
    repack.restore_model(draft)
    for p, before in zip(projs, snap, strict=True):
        assert type(p) is nn.QuantizedLinear
        for got, ref_a in zip((p.weight, p.scales, p.biases), before, strict=True):
            assert np.array_equal(np.array(got.view(mx.uint8)), ref_a)


@lane_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_simd_record_drafter_prefill_and_table(dtype, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    k, n_wide = 256, 1024
    assert matmul._lane_stored_layout(16, (n_wide,), k, 64, 4, False).stored
    assert repack._native_simd_qmm_splits(64, n_wide, k, 64) > 1
    assert repack._native_simd_qmm_splits(512, n_wide, k, 64) == 1
    draft = _simd_draft_fixture(bits=4, gs=64, dtype=dtype, k=k, n_q=n_wide, n_kv=n_wide, n_ff=n_wide, layers=1)
    p = draft.layers[0].self_attn.k_proj
    src = tuple(p[f] for f in repack.STOCK_FIELDS)
    x = mx.random.normal((512, k), key=mx.random.key(73)).astype(dtype)
    exp_table = matmul.lane_qmm(x[:16], *src, 64, 4)
    exp_split = mx.quantized_matmul(x[:64], *src, transpose=True, group_size=64, bits=4)
    exp_full = mx.quantized_matmul(x, *src, transpose=True, group_size=64, bits=4)
    mx.eval(exp_table, exp_split, exp_full)
    del src
    repack.repack_draft(draft, nn.Module().eval())
    assert repack.simd_record(p)
    assert mx.array_equal(p(x[:16]).view(mx.uint16), exp_table.view(mx.uint16)).item()
    rtol = 0.008 if dtype == mx.bfloat16 else 0.001
    with patch.object(matmul, "simd_record_unpack", side_effect=AssertionError):
        for m, exp in ((64, exp_split), (512, exp_full)):
            got = p(x[:m][None])[0]
            assert mx.allclose(got.astype(mx.float32), exp.astype(mx.float32), atol=0.0001, rtol=rtol).item()
    repack.restore_model(draft)


@lane_only
def test_simd_record_drafter_lifecycle(monkeypatch, tmp_path):
    import gc
    from threading import Event, Thread
    from weakref import ref

    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    target = nn.Module().eval()
    target.embed_tokens = nn.QuantizedEmbedding(64, 256, bits=4, group_size=64).eval().freeze()
    target.lm_head = _qlinear(256, 96, bits=4, group_size=64, dtype=mx.bfloat16, freeze=True)
    mx.eval(target.parameters())

    draft = _simd_draft_fixture(layers=2)
    draft.embed_tokens = target.embed_tokens
    draft.lm_head = target.lm_head
    projs = _draft_projs(draft)
    layer1 = draft.layers[1]
    copies = [np.array(p.weight) for p in projs]

    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising=False)
    repack.repack_draft(draft, target)
    assert all(type(p) is nn.QuantizedLinear for p in projs)

    head_src = tuple(target.lm_head[f] for f in repack.STOCK_FIELDS)
    head_rec = repack.RepackedRecordLinear(matmul.simd_record_pack(head_src, 4, 64), mx.bfloat16, bits=4, group_size=64)
    vars(head_rec)["_repack_profile"] = repack._SIMD_PROFILE
    assert repack._install_one(target.lm_head, head_src, head_rec)
    del head_src, head_rec

    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    for env in ("UNSLOTH_MLX_LANE_QMM", "UNSLOTH_MLX_VERIFY_QMV_ROWS"):
        with monkeypatch.context() as mp:
            mp.setenv(env, "0")
            repack.repack_draft(draft, target)
            assert all(type(p) is nn.QuantizedLinear for p in projs)
    plain = nn.Module()
    plain.layers = list(draft.layers)
    repack.repack_draft(plain, target)
    assert all(type(p) is nn.QuantizedLinear for p in projs)
    draft.lora_a = draft.lora_b = mx.zeros(1)
    repack.repack_draft(draft, target)
    assert all(type(p) is nn.QuantizedLinear for p in projs)
    del draft["lora_a"], draft["lora_b"]

    bad_v = _qlinear(256, 64, bits=2, group_size=64, dtype=mx.bfloat16, freeze=True)
    mx.eval(bad_v.parameters())
    good_v = layer1.self_attn.v_proj
    layer1.self_attn.v_proj = bad_v
    repack.repack_draft(draft, target)
    assert all(repack.simd_record(p) for p in projs[:7])
    assert all(type(p) is nn.QuantizedLinear for p in (layer1.self_attn.q_proj, layer1.self_attn.k_proj, bad_v))
    assert all(repack.simd_record(p) for p in (layer1.self_attn.o_proj, layer1.mlp.gate_proj, layer1.mlp.up_proj, layer1.mlp.down_proj))
    repack.restore_model(draft)
    assert repack.simd_record(target.lm_head)
    layer1.self_attn.v_proj = good_v

    pack = matmul.simd_record_pack
    for msg, raises in (("failed draft pack", True), ("metal out of memory", False)):
        calls = [0]
        def fail_layer1(source, bits, gs, _msg=msg):
            calls[0] += 1
            if calls[0] == 10:
                raise RuntimeError(_msg)
            return pack(source, bits, gs)
        with patch.object(matmul, "simd_record_pack", fail_layer1):
            if raises:
                with pytest.raises(RuntimeError, match="failed draft pack"):
                    repack.repack_draft(draft, target)
            else:
                repack.repack_draft(draft, target)
        assert all(type(p) is nn.QuantizedLinear for p in projs) and repack.simd_record(target.lm_head)

    stock0 = tuple(np.array(projs[0][f].view(mx.uint8)) for f in repack.STOCK_FIELDS)
    old_refs = [ref(p.weight) for p in projs]
    repack.repack_draft(draft, target)
    gc.collect()
    assert all(repack.simd_record(p) for p in projs) and all(r() is None for r in old_refs)
    assert draft.embed_tokens is target.embed_tokens and draft.lm_head is target.lm_head and repack.simd_record(target.lm_head)
    for f, ref_a in zip(repack.STOCK_FIELDS, stock0, strict=True):
        assert np.array_equal(np.array(projs[0][f].view(mx.uint8)), ref_a)
    assert repack.simd_record(projs[0])
    cloned = copy(projs[7])
    assert type(cloned) is nn.QuantizedLinear and np.array_equal(np.array(cloned.weight), copies[7])
    saved_path = tmp_path / "draft_part.safetensors"
    projs[7].save_weights(str(saved_path))
    assert np.array_equal(mx.load(str(saved_path))["weight"], copies[7]) and type(projs[7]) is nn.QuantizedLinear
    repack.restore_model(draft)
    assert repack.simd_record(target.lm_head)
    for p, expected in zip(projs, copies, strict=True):
        assert type(p) is nn.QuantizedLinear and np.array_equal(np.array(p.weight), expected)

    def run_concurrent_restore(restore_fn, pause_at):
        mid, resume, restored = Event(), Event(), Event()
        calls = [0]
        def slow_pack(source, bits, gs):
            calls[0] += 1
            if calls[0] == pause_at:
                mid.set()
                assert resume.wait(10)
            return pack(source, bits, gs)
        def run_restore():
            assert mid.wait(10)
            restore_fn()
            restored.set()
        t = Thread(target=run_restore)
        t.start()
        try:
            with patch.object(matmul, "simd_record_pack", slow_pack):
                t_pack = Thread(target=repack.repack_draft, args=(draft, target))
                t_pack.start()
                assert mid.wait(10)
                assert not restored.wait(0.05)
                resume.set()
                t_pack.join(10)
        finally:
            resume.set()
            t.join(10)
        assert not t.is_alive() and not t_pack.is_alive()
        assert all(type(p) is nn.QuantizedLinear for p in projs)

    run_concurrent_restore(lambda: repack.restore_draft(draft), pause_at=1)

    assert inference.pin_fast_verify(target, True)
    repack.repack_draft(draft, target)
    assert repack.simd_record(target.lm_head) and all(repack.simd_record(p) for p in projs)
    vars(target).pop(inference._FAST_VERIFY_PIN, None)
    with patch.object(repack, "restore_draft", side_effect=RuntimeError("metal out of memory")), pytest.raises(RuntimeError, match="out of memory"):
        repack.restore_model(target)
    assert all(repack.simd_record(p) for p in projs)
    assert not inference.pin_fast_verify(target, False)
    assert type(target.lm_head) is nn.QuantizedLinear and not inference._fast_verify_state(target).get("_unsloth_repacked_drafters")
    for p, expected in zip(projs, copies, strict=True):
        assert type(p) is nn.QuantizedLinear and np.array_equal(np.array(p.weight), expected)

    vars(target).pop(inference._FAST_VERIFY_PIN, None)
    vars(target).pop(inference._FAST_VERIFY_CALLER, None)
    vars(target).pop(inference._FAST_VERIFY_RETIRED, None)
    gc.collect()
    assert not repack.has_tiles()
    for restore in (lambda: repack.restore_draft(draft), lambda: repack.restore_model(target)):
        run_concurrent_restore(restore, pause_at=1)
    entered = Event()
    with repack.conversion_lock:
        with patch.object(repack, "verify_compatible", side_effect=lambda: entered.set() or True):
            t_late = Thread(target=repack.repack_draft, args=(draft, target))
            t_late.start()
            assert entered.wait(10)
            assert not inference.pin_fast_verify(target, False)
    t_late.join(10)
    assert not t_late.is_alive() and all(type(p) is nn.QuantizedLinear for p in projs)

    inference.lane_drafter_projections(draft)
    assert all(vars(type(p)).get("_unsloth_lane_native") is nn.QuantizedLinear for p in projs)
    vars(target).pop(inference._FAST_VERIFY_PIN, None)
    vars(target).pop(inference._FAST_VERIFY_CALLER, None)
    vars(target).pop(inference._FAST_VERIFY_RETIRED, None)
    calls = [0]
    def fail_wrapped(source, bits, gs):
        calls[0] += 1
        if calls[0] == 10:
            raise RuntimeError("wrapped fail")
        return pack(source, bits, gs)
    with patch.object(matmul, "simd_record_pack", fail_wrapped), pytest.raises(RuntimeError, match="wrapped fail"):
        repack.repack_draft(draft, target)
    for p, expected in zip(projs, copies, strict=True):
        assert not repack.simd_record(p) and vars(type(p)).get("_unsloth_lane_native") is nn.QuantizedLinear
        assert np.array_equal(np.array(p.weight), expected)

    class _StubDrafter:
        def __init__(self, m, t, **kw):
            self.model, self._draft, self.fast_verify, self.predraft_rows, self.wide_rows, self.attention_tree = m, None, False, 0, 0, False
    draft.candidate_selector = None
    with patch.object(speculative, "ContextDrafter", _StubDrafter):
        d1 = speculative._built(speculative.ContextDrafter, draft, target, fast_verify=True)
        d2 = speculative._built(speculative.ContextDrafter, draft, target, fast_verify=True)
        assert all(repack.simd_record(p) for p in projs) and vars(target)["_unsloth_drafter_leases"] == 2
        with patch.object(repack, "_restore", side_effect=AssertionError):
            with patch.object(mx, "eval", side_effect=AssertionError):
                del d1
                gc.collect()
            assert all(repack.simd_record(p) for p in projs) and vars(target)["_unsloth_drafter_leases"] == 1
            def fail_second(m, t, **kw):
                raise RuntimeError("second wrap failed")
            with patch.object(speculative, "ContextDrafter", fail_second), pytest.raises(RuntimeError, match="second wrap failed"):
                speculative._built(speculative.ContextDrafter, draft, target, fast_verify=True)
            assert all(repack.simd_record(p) for p in projs) and vars(target)["_unsloth_drafter_leases"] == 1
            with patch.object(mx, "eval", side_effect=AssertionError):
                del d2
                gc.collect()
            assert all(repack.simd_record(p) for p in projs)
            assert "_unsloth_drafter_leases" not in vars(target) and inference._FAST_VERIFY_PIN not in vars(target)
        d_off = speculative._built(speculative.ContextDrafter, draft, target, fast_verify=False)
        for p, expected in zip(projs, copies, strict=True):
            assert not repack.simd_record(p) and vars(type(p)).get("_unsloth_lane_native") is nn.QuantizedLinear
            assert np.array_equal(np.array(p.weight), expected)
        del d_off
        gc.collect()
        def fail_fresh(m, t, **kw):
            assert all(repack.simd_record(p) for p in projs)
            raise RuntimeError("fresh wrap failed")
        with patch.object(speculative, "ContextDrafter", fail_fresh), pytest.raises(RuntimeError, match="fresh wrap failed"):
            speculative._built(speculative.ContextDrafter, draft, target, fast_verify=True)
        for p, expected in zip(projs, copies, strict=True):
            assert not repack.simd_record(p) and np.array_equal(np.array(p.weight), expected)
        with patch.object(speculative, "ContextDrafter", fail_fresh), patch.object(
                repack, "_restore", side_effect=RuntimeError("no memory")), pytest.raises(RuntimeError, match="no memory"):
            speculative._built(speculative.ContextDrafter, draft, target, fast_verify=True)
        assert "_unsloth_drafter_leases" not in vars(target) and inference._FAST_VERIFY_PIN not in vars(target)
        repack.restore_draft(draft)
