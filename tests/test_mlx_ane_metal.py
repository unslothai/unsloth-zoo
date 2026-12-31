# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import concurrent.futures
import gc
import os
import time
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX and the Neural Engine runtime", allow_module_level = True)

import mlx.nn as nn  # noqa: E402

from unsloth_zoo.mlx import ane, inference, matmul, nax, repack  # noqa: E402

if not ane.available():
    pytest.skip("no Neural Engine runtime", allow_module_level = True)

HIDDEN, CHANNELS, TILE = 256, 1024, 64


class SwiGLU(nn.Module):
    def __init__(self, act = nn.silu, hidden = HIDDEN):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, CHANNELS, bias = False)
        self.up_proj = nn.Linear(hidden, CHANNELS, bias = False)
        self.down_proj = nn.Linear(CHANNELS, hidden, bias = False)
        self.act = act

    def __call__(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class Model(nn.Module):
    def __init__(self, act = nn.silu, tower = False):
        super().__init__()
        self.tower = [SwiGLU(act, hidden = 2 * HIDDEN)] if tower else []   # a wider vision MLP, visited first
        self.layers = [SwiGLU(act), SwiGLU(act)]


def _model(act = nn.silu, seed = 0, tower = False):
    mx.random.seed(seed)
    model = Model(act, tower)
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size = 64, bits = 4)
    model.eval()
    return model


@pytest.fixture(autouse = True)
def _split_on(monkeypatch):   # a scope without a decision reads the switch
    monkeypatch.setenv(ane.OPT_IN, "1")


def _rows(n, seed = 1):
    return (mx.random.normal((1, n, HIDDEN), key = mx.random.key(seed)) * 0.5).astype(mx.bfloat16)


def _cosine(a, b):
    a, b = a.astype(mx.float32).reshape(-1), b.astype(mx.float32).reshape(-1)
    return ((a * b).sum() / mx.sqrt((a * a).sum() * (b * b).sum())).item()


@pytest.fixture
def prepared(monkeypatch):
    monkeypatch.setattr(ane, "_DOWN_SLAB", 256)   # several down slabs at this size
    model = _model()
    status = ane.prepare_ane_prefill(model, tile = TILE, share = 0.5)
    assert status.layers == 2 and status.reason == ""
    model.__dict__["_unsloth_ane_prepared"] = True
    yield model
    ane.release_ane_prefill(model)


def test_split_tiles_match_the_native_mlp_and_the_rest_stays_native(prepared):
    mlp = prepared.layers[1]
    x = _rows(2 * TILE + 5)
    native = mlp(x)
    with ane.ane_prefill_mlp(prepared):
        split = mlp(x)
        decode = mlp(x[:, :3])
    assert type(mlp) is SwiGLU
    assert split.shape == native.shape and split.dtype == native.dtype
    assert _cosine(split[:, :2 * TILE], native[:, :2 * TILE]) > 0.999
    error = mx.abs(split[:, :2 * TILE] - native[:, :2 * TILE]).max() / mx.abs(native[:, :2 * TILE]).max()
    assert error.item() < 0.05   # cosine alone would accept a scaled output
    assert not mx.array_equal(split[:, :2 * TILE], native[:, :2 * TILE]).item()
    assert mx.array_equal(split[:, 2 * TILE:], mlp(x[:, 2 * TILE:])).item()       # the short tail did not
    assert mx.array_equal(decode, mlp(x[:, :3])).item()


def test_bank_weight_rows_match_eager_quantization():
    w = mx.random.normal((32, HIDDEN), key = mx.random.key(7))
    w[0] = 0
    w[1, 0] = -20
    w[-1] *= 0.003
    scales = mx.maximum(mx.abs(w).max(axis = 1), 1e-8) / 127
    codes = mx.clip(mx.round(w / scales[:, None]), -127, 127).astype(mx.int8)
    got, stored = ane._int8_rows(w)
    assert got.dtype == mx.int8 and stored.dtype == mx.float16
    assert mx.array_equal(got, codes).item()
    assert mx.array_equal(stored.view(mx.uint16), scales.astype(mx.float16).view(mx.uint16)).item()


def test_split_rotates_outliers_and_scales_each_token(prepared):
    mlp = prepared.layers[1]
    x = _rows(TILE)
    x[0, 0] = 0
    x[0, 1, 0] = -32
    x[0, -1] *= 0.5
    assert mx.abs(ane._rotate(x[0, 1])).max().item() < 8
    request = mlp.__dict__[ane._STATE].request
    with ane.ane_prefill_mlp(prepared), patch.object(request, "run", wraps = request.run) as run:
        y = mlp(x)
        run.assert_called_once()
    assert not mlp.__dict__[ane._STATE].failed and not mx.any(y[0, 0]).item()
    expected = mlp(x)
    for i in (1, 2, -1):
        assert _cosine(y[0, i], expected[0, i]) > 0.999
        assert (mx.abs(y[0, i] - expected[0, i]).max() / mx.abs(expected[0, i]).max()).item() < 0.05


def test_nonfinite_rotated_input_uses_gpu_for_this_call(prepared):
    mlp = prepared.layers[1]
    request = mlp.__dict__[ane._STATE].request
    with ane.ane_prefill_mlp(prepared), patch.object(request, "run", wraps = request.run) as run:
        for value in (4096, -4096, float("inf"), float("nan")):
            x = _rows(TILE)
            x[0, -2] = value
            expected = SwiGLU.__call__(mlp, x)
            got = mlp(x)
            assert mx.array_equal(got, expected, equal_nan = True).item()
            assert mx.all(mx.isfinite(got[0, -2])).item() == mx.isfinite(x[0, -2, 0]).item()
            run.assert_not_called()
        mlp(_rows(TILE))
        run.assert_called_once()


def test_ane_surface_checks_the_transposed_half_values():
    x = _rows(TILE)[0].astype(mx.float16)
    x[-2, -3] = -0.0
    with patch.object(ane, "_surface_kernel", wraps = ane._surface_kernel) as kernel:
        planes, valid = ane._surface_transpose(x)
        kernel.assert_called_once()
    assert valid.item() and mx.array_equal(planes.view(mx.uint16), x.T.view(mx.uint16)).item()
    x[-11, -10] = float("nan")
    assert not ane._surface_transpose(x)[1].item()
    assert not ane._surface_transpose(x.T, mx.zeros_like(x))[1].item()
    with patch.object(ane, "_surface_kernel", side_effect = AssertionError):
        assert not ane._surface_transpose(x[:, 1:])[1].item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("rows", [TILE, TILE - 1])
def test_split_merge_rounds_once(dtype, rows):
    y = _rows(rows)[0].astype(dtype)
    y[-1, 2] = 1e6 if dtype == mx.bfloat16 else -128
    partial = mx.contiguous(mx.random.normal((HIDDEN, rows), key = mx.random.key(2)).astype(mx.float16))
    expected = (y.astype(mx.float32) + partial.T.astype(mx.float32)).astype(dtype)
    got = ane._merge(y, partial)
    assert got.dtype == dtype and mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item()


def test_nonfinite_partial_disables_the_split(prepared, monkeypatch):
    mlp = prepared.layers[1]
    split = mlp.__dict__[ane._STATE]
    partial = split.surfaces.output.array("float16", (HIDDEN, TILE))
    partial.fill(0)
    partial[-1, -2] = -float("inf")
    monkeypatch.setattr(split.request, "run", lambda: None)
    x = _rows(TILE)
    with ane.ane_prefill_mlp(prepared):
        got = mlp(x)
    assert split.failed and mx.array_equal(got, mlp(x)).item()


def test_layers_share_a_program_that_unloads_with_the_last(prepared):
    first, second = (mlp.__dict__.pop(ane._STATE) for mlp in prepared.layers)
    first.close()
    assert first.program is second.program and second.program._finalizer.alive
    second.close()
    assert not second.program._finalizer.alive


def test_a_partial_tile_worth_padding_takes_the_split(prepared):
    mlp = prepared.layers[1]
    mlp.__dict__[ane._STATE].pad_from = TILE // 2
    x, alone, short = _rows(TILE + TILE // 2 + 3), _rows(TILE // 2, seed = 2), _rows(TILE + TILE // 2 - 1, seed = 3)
    with ane.ane_prefill_mlp(prepared):
        split, split_alone, split_short = mlp(x), mlp(alone), mlp(short)
    for got, native in ((split[:, TILE:], mlp(x[:, TILE:])), (split_alone, mlp(alone))):
        assert got.shape == native.shape and _cosine(got, native) > 0.999
        assert (mx.abs(got - native).max() / mx.abs(native).max()).item() < 0.05
        assert not mx.array_equal(got, native).item()
    assert mx.array_equal(split_short[:, TILE:], mlp(short[:, TILE:])).item()   # a tail below the threshold


def test_short_tile_shares_the_bank_and_keeps_full_tiles(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_MLX_DENSE_PREFILL", "0")
    monkeypatch.setenv("UNSLOTH_MLX_INT8_PREFILL", "0")
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    times = iter([10, 5, 8, 20, 18])
    monkeypatch.setattr(ane, "_median_ms", lambda f: (mx.eval(f()), next(times))[1])
    model = _model()
    n = ane._TILE // 2
    x = _rows(2 * n)
    with ane.ane_prefill_mlp(model):
        for mlp in model.layers:
            split = mlp.__dict__[ane._STATE]
            cut = split.short_from
            assert cut == 980
            with patch.object(split.short_request, "run", wraps = split.short_request.run) as run:
                short, full = mlp(x[:, :n + 5]), mlp(x)
                padded = mlp(x[:, :cut])
                mlp(x[:, :split.pad_from + n - cut])
                with patch.object(ane, "_relieve") as relieve:
                    below = mlp(x[:, :cut - 1])
                    relieve.assert_not_called()
                assert run.call_count == 2
            native = SwiGLU.__call__(mlp, x)
            for got, expected in ((short[:, :n], native[:, :n]), (padded, native[:, :cut])):
                assert _cosine(got, expected) > 0.999
                assert (mx.abs(got - expected).max() / mx.abs(expected).max()).item() < 0.05
            assert mx.array_equal(short[:, n:], SwiGLU.__call__(mlp, x[:, n:n + 5])).item()
            assert mx.array_equal(below, SwiGLU.__call__(mlp, x[:, :cut - 1])).item()
            assert mx.array_equal(full, split(x[0])[None]).item()
    ane.release_ane_prefill(model)
    key = next(key for key in ane._load_cache() if "|short " in key)
    ane._store_cache(key, {"gpu_ms": 20, "split_ms": 19, "pad_from": 973})
    assert ane.prepare_ane_prefill(model).layers == 2
    assert all(layer.__dict__[ane._STATE].short_from == n for layer in model.layers)
    ane.release_ane_prefill(model)
    probe, other = ane._candidates(model)
    route = ane._route
    for changed in ((n, 2 * n), (n,), (2 * n,)):
        def mixed(mlp, tile, changed = changed):
            return "int8/int8/int8" if mlp is other and tile in changed else route(mlp, tile)

        with patch.object(ane, "_route", mixed):
            assert ane.prepare_ane_prefill(model).layers == 2
            assert [layer.__dict__[ane._STATE].short_from for layer in (probe, other)] == [n, None]
        ane.release_ane_prefill(model)
    build = ane._bank_program

    def single(*args):
        if args[-1]:
            raise ane.AneError("extra procedures unavailable")
        return build(*args)

    monkeypatch.setattr(ane, "_bank_program", single)
    assert ane.prepare_ane_prefill(model).layers == 2
    assert all(layer.__dict__[ane._STATE].short_request is None for layer in model.layers)
    ane.release_ane_prefill(model)
    monkeypatch.setattr(ane, "_bank_program", build)
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "slow"))
    times = iter([10, 5, 8, 5, 5])
    assert ane.prepare_ane_prefill(model).layers == 2
    assert all(layer.__dict__[ane._STATE].short_from is None for layer in model.layers)
    ane.release_ane_prefill(model)
    with patch.object(ane, "_short_tile", side_effect = concurrent.futures.TimeoutError):
        status = ane.prepare_ane_prefill(model)
        assert status.layers == 0 and status.code == "timed_out"
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "already_fast"))
    times = iter([10, 5, 5, 10, 6])
    with ane.ane_prefill_mlp(model):
        mlp = model.layers[0]
        split = mlp.__dict__[ane._STATE]
        assert (split.pad_from, split.short_from) == (n, 653)
        with patch.object(split.short_request, "run", wraps = split.short_request.run) as run, patch.object(
            split.request, "run", wraps = split.request.run
        ) as full:
            short = mlp(x[:, :1394])
            assert run.call_count == 1
            full.assert_not_called()
            mlp(x[:, :1395])
            assert run.call_count == 1
            full.assert_called_once()
            assert not split.failed
            both = mlp(mx.concatenate([x, x[:, :1394]], axis = 1))
            assert run.call_count == full.call_count == 2
            assert mx.array_equal(both[:, 2 * n:], short).item()
            mlp(mx.concatenate([x, x[:, :split.short_from]], axis = 1))
            assert run.call_count == full.call_count == 3
    ane.release_ane_prefill(model)
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "equal"))
    times = iter([10, 5, 5, 17, 16])
    assert ane.prepare_ane_prefill(model).layers == 2
    assert all(layer.__dict__[ane._STATE].short_from is None for layer in model.layers)
    ane.release_ane_prefill(model)


def test_packed_ane_pairs_only_equal_faster_tiles(monkeypatch, tmp_path):
    if not matmul.lane_qmm_available():
        pytest.skip(reason = "the lane kernel needs an Apple GPU")
    monkeypatch.setenv("UNSLOTH_MLX_INT8_PREFILL", "0")
    monkeypatch.setenv("UNSLOTH_MLX_DENSE_PREFILL", "0")
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    model = _wide_model(packed = True)
    times = iter([10, 5, 8, 20, 18, 8, 6])
    monkeypatch.setattr(ane, "_median_ms", lambda f, **kw: (mx.eval(f()), next(times))[1])
    x = mx.random.normal((1, ane._TILE, 2 * HIDDEN)).astype(mx.bfloat16)
    with ane.ane_prefill_mlp(model, True):
        for mlp in model.layers:
            split = vars(mlp)[ane._STATE]
            expected = split(x[0])
            with patch.object(split.short_request, "run", wraps = split.short_request.run) as run:
                assert mx.array_equal(mlp(x)[0].view(mx.uint16), expected.view(mx.uint16)).item()
                assert run.call_count == 2
                with patch.object(ane, "_route", lambda m, n: split.route if n == ane._TILE else "other"):
                    mlp(x)
                assert run.call_count == 2
        times = iter([100, 96, 6, 8])
        assert ane._pair_policy(split, "below_margin", x.dtype) == (False, True)
        assert ane._pair_policy(split, "slower", x.dtype) == (False, True)
        times = iter([8, 6])
        def signed_zero(self, rows):
            out = mx.zeros_like(rows)
            if len(rows) < ane._TILE:
                out[-1, 1] = -0.0
            return out

        with patch.object(ane._Split, "__call__", signed_zero):
            assert ane._pair_policy(split, "different", x.dtype) == (False, False)
            assert ane._pair_policy(split, "slower", x.dtype) == (False, True)
    ane.release_ane_prefill(model)
    with (patch.object(ane._Split, "__call__", side_effect = AssertionError),
          patch.object(ane, "_surface_transpose", wraps = ane._surface_transpose) as warm):
        assert ane.prepare_ane_prefill(model).layers == 2
        assert {c.args[1].dtype if len(c.args) == 2 else None for c in warm.call_args_list} == {
            None, mx.float16, mx.bfloat16, mx.float32}
    ane.release_ane_prefill(model)


def test_ane_overlaps_only_matching_projection_halves(monkeypatch, tmp_path):
    if not matmul.lane_qmm_available():
        pytest.skip(reason = "the lane kernel needs an Apple GPU")
    glimmer = pytest.importorskip("mlx_vlm.models.muse_glimmer.language")
    monkeypatch.setenv("UNSLOTH_MLX_INT8_PREFILL", "0")
    monkeypatch.setenv("UNSLOTH_MLX_DENSE_PREFILL", "0")
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    times = iter([10, 5, 8, 20, 18, 6, 8, 10, 9, 10, 10])
    monkeypatch.setattr(ane, "_median_ms", lambda f, **kw: (mx.eval(f()), next(times))[1])
    model = _wide_model(packed = True)
    config = glimmer.TextConfig(
        hidden_size = 512, intermediate_size = CHANNELS, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 64, layer_types = ["full_attention"], layer_rope_theta = [0])
    layer, other = (glimmer.DecoderLayer(config, 0) for _ in range(2))
    for block, bits, mlp in zip((layer, other), (5, 4), model.layers):
        block.set_dtype(mx.bfloat16)
        nn.quantize(block, group_size = 64, bits = bits)
        block.mlp = mlp
        block.eval()
    model.layers = [other, layer]
    x = mx.random.normal((1, ane._TILE, 512)).astype(mx.bfloat16)
    with ane.ane_prefill_mlp(model, True), inference.fused_centered_decoder(layer):
        split = vars(layer.mlp)[ane._STATE]
        assert vars(other.mlp)[ane._STATE].overlap is None
        with patch.object(split, "overlap", None):
            expected = layer(x)
        submitted, request = [], split.short_request.run

        def record():
            submitted.append([c.args[0] for c in enqueue.call_args_list])
            return request()

        with (patch.object(mx, "async_eval", wraps = mx.async_eval) as enqueue,
              patch.object(split.surfaces.input, "write", wraps = split.surfaces.input.write) as write,
              patch.object(split.short_request, "run", side_effect = record) as run):
            assert mx.array_equal(layer(x).view(mx.uint16), expected.view(mx.uint16)).item()
            assert run.call_count == 2 and not split.failed
            assert any(v is write.call_args_list[1].args[0] for v in submitted[0])
            with patch.object(inference, "prefill_route", lambda p, n: "stock" if n == ane._TILE else "dense"):
                layer(x)
            assert run.call_count == 2
            widths, original = [], nn.QuantizedLinear.__call__

            def drift(p, rows):
                y = original(p, rows)
                if p is layer.self_attn.o_proj:
                    widths.append(rows.shape[1])
                    if rows.shape[1] < ane._TILE:
                        y[0, -1, 2] += 1
                return y

            class ConcurrentRejection(dict):
                def get(self, key):
                    previous = super().get(key)
                    self[key] = False
                    return previous

            split.group.projections = ConcurrentRejection()
            with patch.object(nn.QuantizedLinear, "__call__", drift):
                with patch.object(ane, "_ABANDONED", [split]):
                    layer(x)
                assert widths == [ane._TILE]
                assert mx.array_equal(layer(x).view(mx.uint16), expected.view(mx.uint16)).item()
                widths.clear()
                layer(x)
                assert widths == [ane._TILE]
            assert run.call_count == 2
    ane.release_ane_prefill(model)
    with patch.object(ane, "_median_ms", side_effect = AssertionError):
        assert ane.prepare_ane_prefill(model).layers == 2
        assert vars(layer.mlp)[ane._STATE].overlap and vars(other.mlp)[ane._STATE].overlap is None
    ane.release_ane_prefill(model)


def test_each_split_reads_its_own_layer(prepared):
    x = _rows(TILE)
    natives = [layer(x) for layer in prepared.layers]
    with ane.ane_prefill_mlp(prepared):
        splits = [layer(x) for layer in reversed(prepared.layers)][::-1]
    for native, split, other in zip(natives, splits, natives[::-1]):
        assert _cosine(split, native) > 0.999 > _cosine(split, other)
        assert not mx.array_equal(split, native).item()
    assert all(ane._STATE in layer.__dict__ for layer in prepared.layers)


def test_a_failed_evaluation_falls_back_to_the_gpu_for_good(prepared, monkeypatch):
    split = prepared.layers[0].__dict__[ane._STATE]

    def fail():
        raise ane.AneError("injected")

    calls = []
    monkeypatch.setattr(split.request, "run", lambda: (calls.append(1), fail()))
    x = _rows(TILE)
    with ane.ane_prefill_mlp(prepared):
        out, again = prepared.layers[0](x), prepared.layers[0](x)
    assert split.failed and len(calls) == 1
    assert ane.ane_prefill_available(prepared) == (True, "", 1)
    assert mx.array_equal(out, prepared.layers[0](x)).item() and mx.array_equal(again, out).item()


def test_a_timed_out_program_is_never_unloaded_and_stops_every_split(prepared, monkeypatch):
    import time

    monkeypatch.setattr(ane, "_ABANDONED", [])
    split, other = (layer.__dict__[ane._STATE] for layer in prepared.layers)
    calls = []
    monkeypatch.setattr(ane, "_WATCHDOG", 0.05)
    monkeypatch.setattr(split.request, "run", lambda: time.sleep(0.5))
    monkeypatch.setattr(other.request, "run", lambda: calls.append(1))
    torn_down = []

    class Spy:   # records a finalizer that actually releases its native object
        def __init__(self, real):
            self.real = real

        def __call__(self):
            if self.real.alive:
                torn_down.append(self)
            return self.real()

        def detach(self):
            return self.real.detach()

    owners = (split.program, split.request, split.surfaces.input, split.surfaces.output)
    for owner in owners:
        monkeypatch.setattr(owner, "_finalizer", Spy(owner._finalizer))
    x = _rows(TILE)
    with ane.ane_prefill_mlp(prepared):
        prepared.layers[0](x)
        out = prepared.layers[1](x)
    assert not calls and not other.failed and mx.array_equal(out, prepared.layers[1](x)).item()
    assert ane.ane_prefill_available(prepared) == (False, "timed_out", 0)
    ane.release_ane_prefill(prepared)
    assert split.failed and split in ane._ABANDONED
    assert not torn_down and not any(owner._finalizer.real.alive for owner in owners)
    time.sleep(0.5)   # let the worker finish before the next test queues behind it


def test_only_the_common_mlp_shape_is_attached():
    model = _model(tower = True)
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 2
    assert ane._STATE not in model.tower[0].__dict__
    ane.release_ane_prefill(model)


@pytest.mark.parametrize("error", [ane.AneError, concurrent.futures.TimeoutError])
def test_a_failed_calibration_leaves_the_model_native(error, monkeypatch, tmp_path):
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))

    def fail(self):
        raise error("injected")

    monkeypatch.setattr(ane._Split, "evaluate", fail)
    model = _model()
    status = ane.prepare_ane_prefill(model, tile = TILE)
    assert status.layers == 0 and "injected" in status.reason
    assert all(ane._STATE not in layer.__dict__ for layer in model.layers)


def test_a_request_that_failed_on_the_worker_does_not_keep_its_program_loaded(monkeypatch, tmp_path):
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    programs, init = [], ane._Bank.__init__

    def tracked(self, *args):
        init(self, *args)
        programs.append(weakref.ref(self.program))

    def fail(self):
        raise ane.AneError("injected")

    monkeypatch.setattr(ane._Bank, "__init__", tracked)
    monkeypatch.setattr(ane._Request, "run", fail)
    assert "injected" in ane.prepare_ane_prefill(_model(), tile = TILE).reason
    for _ in range(100):   # the worker drops the job just after it hands back the error
        gc.collect()
        if programs and all(ref() is None for ref in programs):
            break
        time.sleep(0.01)
    assert programs and all(ref() is None for ref in programs)


@pytest.mark.parametrize("replaced", ["projection", "unquantized", "scales"])
def test_a_replaced_projection_detaches_the_split(prepared, replaced):
    mlp = prepared.layers[0]
    if replaced == "projection":
        mlp.gate_proj = nn.QuantizedLinear(HIDDEN, CHANNELS, bias = False, group_size = 64, bits = 4)
    elif replaced == "unquantized":   # like an adapter wrapper: no scales or biases
        mlp.gate_proj = nn.Linear(HIDDEN, CHANNELS, bias = False)
        mlp.gate_proj.set_dtype(mx.bfloat16)
    else:
        mlp.down_proj.scales = mlp.down_proj.scales * 2
    x = _rows(TILE)
    with ane.ane_prefill_mlp(prepared):
        out = mlp(x)
    assert ane._STATE not in mlp.__dict__ and mx.array_equal(out, mlp(x)).item()


def test_overlapping_scopes_keep_the_split_until_the_last_exit(prepared):
    first, second = ane.ane_prefill_mlp(prepared), ane.ane_prefill_mlp(prepared)
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert type(prepared.layers[0]) is not SwiGLU
    second.__exit__(None, None, None)
    assert type(prepared.layers[0]) is SwiGLU


@pytest.mark.parametrize("multirow", [False, True])
def test_only_swiglu_mlps_are_attached(multirow):
    class Scaled(SwiGLU):
        def __call__(self, x):
            y = super().__call__(x)
            return y * 8 if x.shape[-2] > 1 else y

    model = _model(act = nn.silu if multirow else nn.gelu)
    if multirow:
        for layer in model.layers:
            layer.__class__ = Scaled
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 0
    assert all(ane._STATE not in layer.__dict__ for layer in model.layers)


def _projection(bits, group_size = 64, inputs = CHANNELS, outputs = HIDDEN, seed = 5):
    mx.random.seed(seed)
    linear = nn.Linear(inputs, outputs, bias = False)
    linear.set_dtype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(linear, group_size = group_size, bits = bits)


def _down(bits, group_size = 64):
    return _projection(bits, group_size)


@pytest.mark.parametrize("change", ["training", "mixed_group_size"])
def test_ineligible_projections_are_not_attached(change):
    model = _model()
    if change == "training":
        model.layers[0].train()
    else:
        model.layers[0].down_proj = _down(4, group_size = 32)
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 1
    assert ane._STATE not in model.layers[0].__dict__ and ane._STATE in model.layers[1].__dict__
    ane.release_ane_prefill(model)


def test_a_projection_with_more_bits_is_split_and_costed_at_its_own(monkeypatch):
    monkeypatch.setattr(ane, "_DOWN_SLAB", 256)
    model = _model()
    mixed, uniform = model.layers
    mixed.down_proj = _down(5)   # as mixed-precision checkpoints raise single down projections
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 2
    model.__dict__["_unsloth_ane_prepared"] = True
    x = _rows(TILE)
    native = mixed(x)
    with ane.ane_prefill_mlp(model):
        split = mixed(x)
    assert _cosine(split, native) > 0.999 and not mx.array_equal(split, native).item()
    assert (mx.abs(split - native).max() / mx.abs(native).max()).item() < 0.05
    assert mixed.__dict__[ane._STATE].rest[2].bits == 5
    k = CHANNELS // 2
    assert ane._split_bytes(mixed, k) == ane._split_bytes(uniform, k) == 3 * 3 * k * HIDDEN   # remainders are views
    ane.release_ane_prefill(model)


@pytest.mark.parametrize("budget_layers", [5, 1])
def test_calibration_runs_on_the_most_common_quantization_and_keys_on_every_projection(budget_layers, monkeypatch,
                                                                                         tmp_path):
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    mx.random.seed(0)
    model = Model()
    model.layers += [SwiGLU() for _ in range(3)]
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size = 64, bits = 4)
    model.eval()
    for end in (0, -1):   # the first layer visited in either order is the minority quantization
        model.layers[end].down_proj = _down(5)
    calibrated, closed, close = [], [], ane._Split.close

    def calibrate(m, mlp, tile, surfaces):
        assert not inference._ONE_TOKEN_FORWARD.get()
        calibrated.append(ane._Split(mlp, CHANNELS // 2, tile, surfaces))
        return 0.5, 10.0, 6.0, calibrated[-1]

    monkeypatch.setattr(ane, "_calibrate", calibrate)
    monkeypatch.setattr(ane._Split, "close", lambda self: (closed.append(self), close(self)))
    cost = ane._split_bytes(model.layers[0], CHANNELS // 2)   # the dearest layer: every layer fits within it
    monkeypatch.setattr(ane, "_memory_budget", lambda: budget_layers * cost)
    with inference.forward_tokens(1):
        assert ane.prepare_ane_prefill(model, tile = TILE).layers == budget_layers
    assert len(calibrated) == 1
    # the layers' banks replace the calibration split, admitted or not
    assert not any(layer.__dict__.get(ane._STATE) is calibrated[0] for layer in model.layers)
    assert closed == [calibrated[0]] and [p.bits for p, *_ in calibrated[0].sources] == [4, 4, 4]
    ane.release_ane_prefill(model)
    keys = {ane._machine_key(model.layers[i], TILE, "stock") for i in (0, 1, 2, 3)}
    model.layers[2].up_proj = _projection(5, inputs = HIDDEN, outputs = CHANNELS)
    model.layers[3].gate_proj = _projection(5, inputs = HIDDEN, outputs = CHANNELS)
    assert len(keys) == 2 and len({ane._machine_key(model.layers[i], TILE, r) for i in (0, 1, 2, 3) for r in "ab"}) == 8
    key = ane._machine_key(model.layers[2], TILE, "stock")
    model.layers[2].up_proj.set_dtype(mx.float16)
    assert ane._machine_key(model.layers[2], TILE, "stock") != key


@pytest.mark.parametrize("split_ms,share", [(9.6, 0.0), (6.0, 0.625)])
def test_calibration_takes_the_balanced_share_only_with_a_gain_and_caches_it(split_ms, share, monkeypatch, tmp_path):
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    # The shares balance at 2/3 of the channels, aligned down to 640 of 1024.
    timings = iter([10.0, 2.5, split_ms])
    monkeypatch.setattr(ane, "_median_ms", lambda function, **_: (function(), next(timings))[1])
    closed, close = [], ane._Split.close
    monkeypatch.setattr(ane._Split, "close", lambda self: (closed.append(self), close(self))[1])
    status = ane.prepare_ane_prefill(_model(), tile = TILE)
    assert (status.layers, status.share) == ((2, share) if share else (0, 0.0))
    assert len(closed) == 1
    monkeypatch.setattr(ane, "_median_ms", None)   # a cached decision measures nothing
    model = _model(seed = 3)
    assert ane.prepare_ane_prefill(model, tile = TILE).layers == (2 if share else 0)
    if share:   # a tile split in 6 of the GPU's 10 ms: padding pays from ceil(64 * 0.6) rows
        assert [layer.__dict__[ane._STATE].pad_from for layer in model.layers] == [39, 39]
    ane.release_ane_prefill(model)


def test_free_memory_admits_layers_by_their_own_cost(monkeypatch):
    mx.random.seed(0)
    model = Model(nn.silu, False)
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size = 64, bits = 4, class_predicate = lambda path, m: hasattr(m, "to_quantized") and (
        {"group_size": 64, "bits": 8} if path.startswith("layers.0") else True))
    model.eval()
    # Wired cost is int8 gate/up/down rows for 512 channels; GPU remainders are views.
    four, eight = ane._split_bytes(model.layers[1], 512), ane._split_bytes(model.layers[0], 512)
    assert four == eight == 3 * 3 * 512 * 256
    for budget, layers in ((four + eight - 1, 1), (four + eight, 2), (min(four, eight) - 1, 0)):
        monkeypatch.setattr(ane, "_memory_budget", lambda: budget)
        status = ane.prepare_ane_prefill(model, tile = TILE, share = 0.5)
        assert status.layers == layers and (status.reason == "not enough free memory") == (not layers)
        assert sum(ane._STATE in layer.__dict__ for layer in model.layers) == layers
        ane.release_ane_prefill(model)


@pytest.mark.parametrize("readings,factor", [([5, 6.5, 7, 9.5, 1, 10], 2.5), ([None, 1.5, 7, 9.5, 1, 10], 5.75),
                                             ([None] * 6, 0.0)])
def test_program_loads_report_the_wired_memory_they_add(readings, factor, monkeypatch):
    monkeypatch.setattr(ane, "_BANK_BYTES", 1)   # one layer per program
    weights = 3 * (CHANNELS // 2) * HIDDEN   # each layer's int8 Neural Engine bytes at share 0.5
    values = iter([None if r is None else r * weights for r in readings])
    monkeypatch.setattr(ane, "_wired_bytes", lambda: next(values))
    model = _model()
    model.layers.append(SwiGLU())
    nn.quantize(model.layers[2], group_size = 64, bits = 4)
    model.layers[2].set_dtype(mx.bfloat16)
    model.layers[2].eval()
    status = ane.prepare_ane_prefill(model, tile = TILE, share = 0.5)
    assert status.layers == 3 and status.wired_factor == pytest.approx(factor)   # the median, not the first or last
    ane.release_ane_prefill(model)


@pytest.mark.parametrize("level,over_layers,kept,bank_bytes", [(1, 0, 3, 1), (2, 0, 3, 1), (1, 1.5, 1, 1),
                                                                (2, 0.5, 2, 1), (4, 0, 0, 1), (2, 0.5, 1, None)])
def test_memory_pressure_releases_layers_from_the_end(level, over_layers, kept, bank_bytes, caplog, monkeypatch):
    # One layer per program releases layer by layer; with two in the last program, both go together.
    monkeypatch.setattr(ane, "_BANK_BYTES", bank_bytes or ane._BANK_BYTES)
    model = _model()
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 2
    model.layers.append(_model(seed = 1).layers[0])
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 1
    model.__dict__["_unsloth_ane_prepared"] = True
    order = [ref() for ref in model.layers[0].__dict__[ane._STATE].group.mlps]
    splits, closed, close = [m.__dict__[ane._STATE] for m in order], [], ane._Split.close
    monkeypatch.setattr(ane._Split, "close", lambda self: (closed.append(self), close(self)))
    wired = sum(ane._WIRED_FACTOR * 3 * s.k * s.hidden for s in splits)
    over = int(over_layers * ane._split_bytes(order[0], CHANNELS // 2))
    monkeypatch.setattr(ane, "_pressure_level", lambda: level)
    monkeypatch.setattr(ane, "_working_set", lambda: 10**12)
    monkeypatch.setattr(ane.mx, "get_active_memory", lambda: 10**12 - wired + over)
    with ane.ane_prefill_mlp(model):
        outputs = [mlp(_rows(TILE)) for mlp in order]
    assert [ane._STATE in mlp.__dict__ for mlp in order] == [True] * kept + [False] * (3 - kept)
    assert {id(s) for s in closed} == {id(s) for s in splits[kept:]}
    assert ane.ane_prefill_available(model) == (bool(kept), "" if kept else "released", kept)
    for mlp, out in zip(order, outputs):   # a released layer's own call already ran natively
        assert mx.array_equal(out, mlp(_rows(TILE))).item() != (ane._STATE in mlp.__dict__)
    warnings = [r for r in caplog.records if "memory pressure" in r.getMessage()]
    assert len(warnings) == (0 if level == 1 and kept == 3 else 1)
    ane.release_ane_prefill(model)


def test_the_split_runs_only_on_the_gpu_route_it_was_tuned_on(monkeypatch, caplog):
    from unsloth_zoo.mlx import inference
    monkeypatch.setattr(inference, "prefill_route",
                        lambda module, rows: "dense" if module.__dict__.get("_unsloth_dense_qmm_scopes") else "stock")
    model = _model()
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 2
    model.__dict__["_unsloth_ane_prepared"] = True
    ran, call = [], ane._Split.__call__
    monkeypatch.setattr(ane._Split, "__call__", lambda self, x, route=None: (ran.append(self), call(self, x, route))[1])
    def runs(scope):
        ran.clear()
        with scope:
            [mlp(_rows(TILE)) for mlp in model.layers]
        return len(ran)
    assert runs(inference.inference_scopes(model)) == 2   # a generation takes the routes prepare read
    monkeypatch.setattr(inference, "prefill_route", lambda module, rows: "int8" if module.__dict__.get(
        "_unsloth_dense_qmm_scopes") and module.weight.shape[0] == HIDDEN else "stock")   # down only
    assert runs(inference.inference_scopes(model)) == runs(inference.inference_scopes(model)) == 0
    assert runs(ane.ane_prefill_mlp(model)) == 2   # standalone, the projections run stock: slower is fine
    assert sum("stock/stock/int8 and the split was tuned on dense" in r.getMessage() for r in caplog.records) == 1
    routed = lambda: [bool(p.__dict__.get("_unsloth_dense_qmm_scopes")) for m in model.layers for p in m.__dict__[ane._STATE].rest]
    scoped = lambda route: lambda module, rows: route if module.__dict__.get("_unsloth_dense_qmm_scopes") else "stock"
    with inference.inference_scopes(model):   # tuned without int8, the remainders stay stock
        assert not any(routed())
    ane.release_ane_prefill(model)
    monkeypatch.setattr(inference, "prefill_route", scoped("int8"))
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 2
    with inference.inference_scopes(model):   # the remainders take the generation's routes
        assert all(routed()) and len(routed()) == 6
    assert runs(inference.inference_scopes(model)) == 2
    monkeypatch.setattr(inference, "prefill_route", scoped("dense"))   # Int8 Prefill off: slower, yet not what it was tuned on
    assert runs(inference.inference_scopes(model)) == runs(inference.inference_scopes(model)) == 0
    assert sum("dense/dense/dense and the split was tuned on int8" in r.getMessage() for r in caplog.records) == 1
    ane.release_ane_prefill(model)


def test_pressure_releases_a_whole_program_wherever_its_layers_sit(monkeypatch):
    model = _model()
    model.layers.append(_model(seed = 1).layers[0])
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 3
    model.layers[1].__dict__.pop(ane._STATE).close()   # as a stale split detaches; its procedure stays loaded
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 1
    splits = [layer.__dict__[ane._STATE] for layer in model.layers]
    wired = ane._WIRED_FACTOR * (splits[0].bank.bytes + splits[1].bank.bytes)   # all three of the first's slices
    monkeypatch.setattr(ane, "_pressure_level", lambda: 1)
    monkeypatch.setattr(ane, "_working_set", lambda: wired - 1)
    monkeypatch.setattr(ane.mx, "get_active_memory", lambda: 0)
    ane._relieve(splits[0].group)
    kept = [ane._STATE in layer.__dict__ for layer in model.layers]
    assert kept in ([True, False, True], [False, True, False])   # one program, with all of its layers
    assert [split.program._finalizer.alive for split in splits] == kept
    ane.release_ane_prefill(model)


def test_the_budget_is_half_of_what_the_model_leaves(monkeypatch):
    monkeypatch.setattr(ane.mx, "device_info", lambda *_: {"memory_size": 1000})
    monkeypatch.setattr(ane.mx, "get_active_memory", lambda: 250)
    assert ane._memory_budget() == 300


def test_a_calibration_split_no_layer_has_memory_for_is_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    timings = iter([10.0, 2.5, 6.0])
    monkeypatch.setattr(ane, "_median_ms", lambda function, **_: (function(), next(timings))[1])
    monkeypatch.setattr(ane, "_memory_budget", lambda: 0)
    closed, close = [], ane._Split.close
    monkeypatch.setattr(ane._Split, "close", lambda self: (closed.append(self.k), close(self)))
    assert ane.prepare_ane_prefill(_model(), tile = TILE).reason == "not enough free memory"
    assert closed == [640]


def test_the_outermost_scope_decides_and_off_never_prepares(monkeypatch):
    from unsloth_zoo.mlx import inference
    model, real = _model(), ane.prepare_ane_prefill
    monkeypatch.setattr(ane, "prepare_ane_prefill", lambda m: real(m, tile = TILE, share = 0.5))
    monkeypatch.delenv(ane.OPT_IN, raising = False)
    with inference.inference_scopes(model):
        assert type(model.layers[0]) is SwiGLU and ane._PREPARED not in model.__dict__
    monkeypatch.setenv(ane.OPT_IN, "1")
    with inference.inference_scopes(model, ane_prefill = False), ane.ane_prefill_mlp(model, True):
        assert type(model.layers[0]) is SwiGLU and ane._PREPARED not in model.__dict__
    with ane.ane_prefill_mlp(model, True), inference.inference_scopes(model, ane_prefill = False):
        assert type(model.layers[1]) is not SwiGLU
    assert type(model.layers[1]) is SwiGLU and ane._DECISION not in model.__dict__
    ane.release_ane_prefill(model)


def test_availability_counts_eligible_layers_then_what_prepare_attached(monkeypatch, tmp_path):
    import json
    from mlx.utils import tree_flatten
    model = _model(tower = True)
    assert ane.ane_prefill_available(model) == (True, "", 2)   # the common shape only
    monkeypatch.setattr(ane, "_memory_budget", lambda: 0)
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 0
    assert ane.ane_prefill_available(model) == (False, "not_enough_memory", 0)
    ane.release_ane_prefill(model)
    assert ane.ane_prefill_available(model) == (True, "", 2)
    monkeypatch.undo()
    assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 2
    assert ane.ane_prefill_available(model) == (True, "", 2)
    ane.release_ane_prefill(model)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    assert ane.ane_prefill_checkpoint_available(tmp_path) == (False, "not_downloaded", 0)
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"group_size": 64, "bits": 4}}))
    assert ane.ane_prefill_checkpoint_available(tmp_path) == (True, "", 2)


def test_a_cached_program_keeps_its_directory_after_the_compiling_owner_closes():
    first, second = _model(seed = 7), _model(seed = 7)
    assert ane.prepare_ane_prefill(first, tile = TILE, share = 0.5).layers == 2
    assert ane.prepare_ane_prefill(second, tile = TILE, share = 0.5).layers == 2
    programs = [m.__dict__[ane._STATE].program for m in (first.layers[0], second.layers[0])]
    assert programs[1].cached and programs[0].directory == programs[1].directory
    ane.release_ane_prefill(first)
    assert os.path.isdir(programs[1].directory), "the second owner's program lost its directory"
    ane.release_ane_prefill(second)
    assert not os.path.isdir(programs[1].directory)


def _wide_model(packed = False, seed = 0):
    mx.random.seed(seed)
    model = Model()
    model.layers = [SwiGLU(hidden = 2 * HIDDEN), SwiGLU(hidden = 2 * HIDDEN)]
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size = 64, bits = 4)
    for mlp in model.layers if packed else ():
        for name in ("gate_proj", "up_proj", "down_proj"):
            p = getattr(mlp, name)
            setattr(mlp, name, repack.RepackedLinear(matmul.lane_pack(p.weight, p.scales, p.biases, 64), p.scales.dtype))
    return model.eval()


def test_streamed_ane_must_repay_displaced_layers_at_both_sizes():
    fast, slow, loss = (6, -4), (3, -7), (-1,)
    assert not ane._stream_refusal([(fast, fast), (fast, fast)], 1)
    assert ane._stream_refusal([(fast, fast), (slow, fast)], 1)
    assert ane._stream_refusal([(fast, fast), (fast, slow)], 1)
    assert not ane._stream_refusal([(fast, fast)] * 2 + [(loss, fast)], 1)
    assert ane._stream_refusal([(fast, fast)] * 2 + [(loss, fast)] * 2, 1)


def test_streamed_ane_padding_floors():
    assert ane._stream_floors(2048, (32, 64), ((2,), (10,))) == (960, 1728)
    assert ane._stream_floors(2048, (33, 66), ((2,), (10,))) == (962, 1738)
    assert ane._stream_floors(2048, (32, 64), ((0,), (10,))) == (1024, 1728)
    assert ane._stream_floors(2048, (32, 64), ((-1,), (10,))) == (1024, 1696)
    assert ane._stream_floors(2048, (32, 64), ((5,), (8,))) == (864, 2048)
    assert ane._stream_floors(2048, (32, 64), ((0,), (0,))) == (1024, 2048)
    assert ane._stream_floors(2048, (0, 64), ((2,), (10,))) == (1024, 2048)


def test_streamed_ane_compares_routes_in_the_same_round(monkeypatch):
    clock, order, y = [0], [], mx.zeros(1)
    monkeypatch.setattr(ane, "time", SimpleNamespace(perf_counter = lambda: clock[0] / 1000))

    def route(*durations):
        samples = iter(durations)
        def run():
            order.append(durations[0])
            clock[0] += next(samples)
            return y
        return run

    calls = [route(1, 37, 42, 40), route(2, 39, 44, 39), route(3, 30, 34, 36)]
    assert ane._stream_savings(calls, 3) == pytest.approx([2, -7])
    assert order == [1, 2, 3] * 2 + [3, 2, 1, 1, 2, 3]


def _stream_model(monkeypatch, layers, bank, admitted):
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    model = _wide_model(packed = True)
    model.layers = [m for seed in range(-(-layers // 2)) for m in _wide_model(True, seed).layers][:layers]
    raw, stock = 3 * (2 * HIDDEN) ** 2, "stock/stock/stock"
    key = ane._machine_key(model.layers[0], TILE, stock)
    for name, value in (("_route", lambda m, n: stock), ("_load_cache", lambda: {key: {"share": 0.5, "gpu_ms": 10, "split_ms": 7}}),
                        ("_store_cache", lambda *args: None), ("_BANK_BYTES", bank * raw), ("_TILE", TILE),
                        ("_memory_budget", lambda: admitted * raw * ane._WIRED_FACTOR), ("_short_tile", lambda *args: TILE // 2),
                        ("_pair_policy_for_layer", lambda *args: (None, None))):
        monkeypatch.setattr(ane, name, value)
    return model, raw


@pytest.mark.parametrize("admitted, wins", [(6, True), (9, True), (9, False)])
def test_streamed_ane_stays_within_resident_admission(admitted, wins, monkeypatch, caplog):
    model, raw = _stream_model(monkeypatch, 13, 5, admitted)
    w, s, b = mx.quantize(mx.random.normal((2 * HIDDEN, CHANNELS)).astype(mx.bfloat16) * 0.02, bits = 5)
    model.layers[6].down_proj = repack.RepackedLinear(matmul.lane_pack(w, s, b, 64, bits = 5), s.dtype, bits = 5).eval()
    routes, stored, runs, evaluate = {id(model.layers[5]): "stock/stock/compact"}, {}, [], ane._Split.evaluate

    def route(m, n):
        assert not repack.publication_lock._is_owned()
        return routes.get(id(m), "stock/stock/stock")

    def policy(split, *args):
        if admitted == 6:   # no short procedure on the resident bank
            split.short_request = split.short_from = None
        return None if admitted == 6 else mx.bfloat16, None

    def record(split, request = None):
        runs.append((type(split), split.sources[-1][1].bits, request is split.short_request))
        evaluate(split, request)

    def time_call(f, **kwargs):
        before = len(runs)
        mx.eval(y := f())
        kind = runs[-1][0] if len(runs) > before else None
        return {None: (10, 20), ane._Split: (7, 13), ane._StreamSplit: (8, 15) if wins else (9, 19)}[kind][y.shape[-2] == TILE]

    def savings(calls, repeats):
        stream, *others = map(time_call, calls)
        return [ms - stream for ms in others]

    for name, value in (("_route", route), ("_store_cache", stored.__setitem__), ("_pair_policy_for_layer", policy),
                        ("_median_ms", time_call), ("_stream_savings", savings)):
        monkeypatch.setattr(ane, name, value)
    monkeypatch.setattr(ane._Split, "evaluate", record)
    same = lambda a, b: mx.array_equal(a, b).item()
    try:
        assert ane.prepare_ane_prefill(model, tile = TILE).layers == (12 if wins else admitted)
        assert stored and all("|stream-v5 " in k for k in stored)
        banks = {vars(m)[ane._STATE].bank for m in model.layers if ane._STATE in vars(m)}
        assert sum(b.bytes for b in banks) == admitted * raw
        assert runs.count((ane._Split, 4, False)) == 1
        assert [runs.count((ane._Split, bits, True)) for bits in (4, 5)] == ([0, 0] if admitted == 6 else [3, 3])
        if not wins:
            assert "streaming declined: short tile" in caplog.text and all(type(b) is ane._Bank for b in banks)
            return
        shared, = [b for b in banks if isinstance(b, ane._StreamBank)]
        assert ane._STATE not in vars(model.layers[0]) and shared.users == 15 - admitted and shared.half.surfaces[0][:-1] == shared.full.surfaces[0][:-1]
        model.__dict__["_unsloth_ane_prepared"] = True
        x, m, compact = mx.random.normal((1, TILE, 2 * HIDDEN)).astype(mx.bfloat16), model.layers[1], model.layers[5]
        for v in (x, x[:, :TILE // 2]):
            expected = [layer(v) for layer in model.layers[1:7]]
            with ane.ane_prefill_mlp(model, True):
                for layer, ref in zip(model.layers[1:7], expected):
                    actual = layer(v)
                    assert not same(actual, ref) and (mx.linalg.norm(actual - ref) / mx.linalg.norm(ref)).item() < 0.05
        split = vars(m)[ane._STATE]
        assert (split.short_from, split.pad_from) == (26, 49)
        gpu25, decode, expected = m(x[:, :25]), m(x[:, :3]), m(x)
        with ane.ane_prefill_mlp(model, True):
            padded = {True: m(x[:, :TILE // 2]), False: m(x)}
            for rows, short in ((25, None), (26, True), (31, True), (45, True), (55, False), (63, False)):
                runs.clear()
                actual = m(x[:, :rows])
                assert [r[2] for r in runs] == ([] if short is None else [short])
                assert rows == 45 or same(actual, gpu25 if short is None else padded[short][:, :rows])
        assert vars(compact)[ane._STATE].route == "stock/stock/compact"
        routes[id(compact)] = "dense/stock/compact"
        gpu = compact(x)
        with ane.ane_prefill_mlp(model):
            assert same(compact(x), gpu)
            with patch.object(shared, "matches", side_effect = AssertionError):
                assert same(m(x[:, :3]), decode)
        bad = x[0, :TILE // 2]
        bad[3] = mx.inf
        with pytest.raises(FloatingPointError):
            split(bad)
        head, (owner, weight), tail = shared.sources[split.procedure]
        shared.sources[split.procedure] = (head, (owner, weight._replace(arrays = (lambda: None,))), tail)
        with ane.ane_prefill_mlp(model), patch.object(shared, "matches", return_value = True):
            assert same(m(x), expected) and split.failed
    finally:
        ane.release_ane_prefill(model)
    assert not shared.full.program._finalizer.alive and not shared.half.program._finalizer.alive


def test_streamed_ane_packs_the_resident_conversion():
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    for bits, dtype, rows, width, rotate in ((4, mx.bfloat16, 64, 1536, True), (5, mx.float16, 64, 1536, True),
                                             (4, mx.float16, 32, 5120, True), (4, mx.float16, 32, 6400, False)):
        stock = mx.quantize(mx.random.normal((rows, width), key = mx.random.key(bits)).astype(dtype), bits = bits)
        p = repack.RepackedLinear(matmul.lane_pack(*stock, 64, bits = bits), dtype, bits = bits)
        values = mx.dequantize(*stock, bits = bits).astype(mx.float32) if width == 1536 else ane._dequantized((p, repack.capture_source(p)))
        expected = ane._int8_rows(ane._rotate(values) if rotate else values)
        actual = ane._stream_pack(repack.capture_source(p), rows, width, width, rotate)
        assert all(mx.array_equal(a, b).item() for a, b in zip(actual, expected))


def test_repacked_projections_split_as_stock_and_stay_unpacked_while_prepared(monkeypatch):
    monkeypatch.setattr(ane, "_DOWN_SLAB", 256)
    bank_program = ane._bank_program

    def build(*args):
        with patch.object(matmul, "lane_unpack", side_effect=AssertionError("rebuilt stock during ANE bank preparation")):
            return bank_program(*args)

    monkeypatch.setattr(ane, "_bank_program", build)
    x = (mx.random.normal((1, 2 * TILE + 5, 2 * HIDDEN), key = mx.random.key(1)) * 0.5).astype(mx.bfloat16)
    outputs, models = [], (_wide_model(), _wide_model(packed = True))
    for model in models:
        assert ane.prepare_ane_prefill(model, tile = TILE, share = 0.5).layers == 2
        model.__dict__["_unsloth_ane_prepared"] = True
        with ane.ane_prefill_mlp(model):
            outputs.append([mlp(x) for mlp in model.layers])
    assert all(mx.array_equal(a, b).item() for a, b in zip(*outputs))
    with patch.object(matmul, "lane_unpack", side_effect=AssertionError("borrowed stock weights")):
        split = models[1].layers[1].__dict__[ane._STATE]
        assert mx.array_equal(split(x[0, TILE:2 * TILE]), outputs[0][1][0, TILE:2 * TILE]).item()
    gate = models[0].layers[0].gate_proj
    assert ane.prepared_source(gate) and not ane.prepared_source(models[0].layers[0])
    if nax.nax_available():   # a split holding stock sources keeps them stock
        assert repack.RepackedLinear.from_stock(gate) is None
    held = models[0].layers[0].__dict__[ane._STATE]   # a released split can outlive its release
    for model in models:
        ane.release_ane_prefill(model)
    assert not ane.prepared_source(gate) and not held.bank.users
    assert not nax.nax_available() or repack.RepackedLinear.from_stock(gate) is not None


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_repacked_ane_gpu_remainder_exact_suffix(group, bits):
    for m, n, k in ((32, 32, 128), (32, 64, 384), (64, 512, 512), (192, 2080, 1152),
                    (192, 2112, 1152), (288, 4160, 384)):
        start, encoding = 128, mx.float16
        logical = mx.float32 if n == 4160 else encoding
        x = mx.random.normal((m, k), key=mx.random.key(12)).astype(logical)
        stock = mx.quantize(mx.random.normal((n, k + start), key=mx.random.key(13)).astype(encoding),
                            group_size=group, bits=bits)
        w, scales, biases = stock
        tile = matmul.lane_pack(*stock, group, bits=bits)
        source = repack.WeightSource((tile,), group, bits, "affine", encoding, encoding)
        remainder = ane._PackedRemainder(source, None, start)
        storage = mx.uint32 if logical == mx.float32 else mx.uint16
        with mx.config.scoped_update(MLX_ENABLE_TF32=1):
            expected = mx.quantized_matmul(x, w[:, start * bits // 32:], scales[:, start // group:].astype(logical),
                                           biases[:, start // group:].astype(logical), transpose=True, group_size=group, bits=bits)
            assert mx.array_equal(remainder(x, tile).view(storage), expected.view(storage)).item()
        if n == 2112:
            shifted = mx.concatenate([mx.zeros((1,), x.dtype), x.flatten()])[1:].reshape(x.shape)
            assert mx.array_equal(remainder(shifted, tile).view(mx.uint16), expected.view(mx.uint16)).item()
            rows, columns = slice(33, 97), slice(65, 265)
            dense = mx.dequantize(*stock, group_size=group, bits=bits)[rows, columns].astype(mx.float32)
            assert mx.array_equal(ane._dequantized((None, source), rows, columns), dense).item()
    if nax.nax_available():
        for dtype in (mx.float16, mx.bfloat16):
            n, k, start = 1024, 1024, 256
            x = mx.random.normal((41, k), key=mx.random.key(17)).astype(dtype)
            stock = mx.quantize(mx.random.normal((n, k + start), key=mx.random.key(18)).astype(dtype),
                                group_size=group, bits=bits)
            w, scales, biases = stock
            expected = nax.int8_qmm(x, w[:, start * bits // 32:], scales[:, start // group:], biases[:, start // group:], bits)
            tile = repack._tile_view(matmul.lane_pack(*stock, group, bits=bits), dtype, dtype, group, bits)
            remainder = ane._PackedRemainder(repack.WeightSource((tile,), group, bits, "affine", dtype, dtype), None, start)
            assert mx.array_equal(remainder(x, tile, int8=True).view(mx.uint16), expected.view(mx.uint16)).item()
            with inference.forward_tokens(1):
                assert mx.array_equal(remainder(x, tile, int8=True).view(mx.uint16), remainder(x, tile).view(mx.uint16)).item()
            if dtype == mx.bfloat16 and bits == 8:
                xr = mx.where(mx.arange(k)[None] == 0, mx.array(1024.0, dtype), mx.where(mx.arange(k)[None] == group, mx.array(2.0, dtype), mx.zeros((41, k), dtype)))
                got_r = remainder(xr, tile, int8=True)
                assert mx.array_equal(got_r.view(mx.uint16), nax.int8_qmm(xr, w[:, start * bits // 32:], scales[:, start // group:], biases[:, start // group:], bits, rowwise=True).view(mx.uint16)).item()
                assert not mx.array_equal(got_r.view(mx.uint16), nax.int8_qmm(xr, w[:, start * bits // 32:], scales[:, start // group:], biases[:, start // group:], bits, rowwise=False).view(mx.uint16)).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_ane_repacked_int8_remainder_retries_on_unsafe_input(dtype, monkeypatch):
    if not nax.nax_available():
        pytest.skip("requires NAX")
    k, channels, tile = 1024, 2048, 64
    gpu_rows, groups = (mx.arange(channels) >= k)[:, None], mx.arange(k // 64)
    gate = (mx.zeros((channels, k // 8), mx.uint32), mx.ones((channels, k // 64), dtype),
            (gpu_rows & ((groups == groups[-1]) | (dtype == mx.float16))).astype(dtype))
    up = (mx.zeros_like(gate[0]).at[:, 0].add(1), mx.full_like(gate[1], 1 / 64), mx.zeros_like(gate[2]))
    down = (mx.zeros((k, channels // 8), mx.uint32).at[:, k // 8].add(1), mx.ones((k, channels // 64), dtype),
            mx.zeros((k, channels // 64), dtype))
    mlp = nn.Module()
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    for name, weight in zip(("gate_proj", "up_proj", "down_proj"), (gate, up, down)):
        setattr(mlp, name, repack.RepackedLinear(matmul.lane_pack(*weight, 64), dtype))
    repack.prepare_repacked_int8(mlp.gate_proj, gate)
    for projection in (mlp.up_proj, mlp.down_proj):
        vars(projection)["_unsloth_repacked_int8_ready"] = None
    split = ane._Split(mlp, k, tile, ane._Surfaces(k, tile))
    band = (mx.where(mx.arange(k) % 64 == 0, 64, 63.9375) if dtype == mx.float16 else
            mx.where(mx.arange(k) == 0, 64, mx.where(mx.arange(k) >= k - 64, 2.0 ** -121, 0)))
    x = mx.broadcast_to(band.astype(dtype), (tile, k))
    try:
        expected = split(x, "stock/stock/stock")
        assert expected[-1, -1].item() == (65472 if dtype == mx.float16 else 2.0 ** -116)
        with inference.nax_quantized_linear(mlp, int8_prefill=True):
            route = ane._route(mlp, tile)
            assert route == ("stock/stock/stock" if dtype == mx.float16 else "int8/stock/stock")
            with patch.object(nax, "_int8_qmm", wraps=nax._int8_qmm) as launch:
                assert mx.array_equal(split(x, route), expected).item()
                assert launch.call_count == (0 if dtype == mx.float16 else 1)
                inference._NAX_INT8_QMM_VERIFIED[("dense", k, k, 64, 4, dtype)] = False
                assert mx.array_equal(split(x / 4, route), split(x / 4, "stock/stock/stock")).item()
                assert launch.call_count == (0 if dtype == mx.float16 else 1)
    finally:
        split.close()


def test_repacked_ane_cold_stock_split_budget_ignores_unsloth_nax_switch(monkeypatch):
    if not nax.nax_available() or not nax.stock_qmm_mirrored():
        pytest.skip("requires stock NAX split-K")
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    monkeypatch.setattr(repack, "_SPLIT_BUDGET", [])
    dtype, k = mx.bfloat16, 4096
    x = mx.random.normal((64, k), key=mx.random.key(12)).astype(dtype)
    stock = mx.quantize(mx.random.normal((k, k), key=mx.random.key(13)).astype(dtype), group_size=64, bits=4)
    tile = matmul.lane_pack(*stock, 64)
    remainder = ane._PackedRemainder(repack.WeightSource((tile,), 64, 4, "affine", dtype, dtype), None, None)
    expected = mx.quantized_matmul(x, *stock, transpose=True, group_size=64, bits=4)
    assert mx.array_equal(remainder(x, tile).view(mx.uint16), expected.view(mx.uint16)).item()


def test_a_source_replaced_while_a_bank_is_built_attaches_none_of_it(monkeypatch):
    model, built = _wide_model(), []
    init = ane._Split.__init__

    def replace_second(split, mlp, *args, **kwargs):
        init(split, mlp, *args, **kwargs)
        built.append(split)
        if len(built) == 1:   # after the bank captured both layers' sources
            model.layers[1].down_proj.scales = model.layers[1].down_proj.scales * 1
    monkeypatch.setattr(ane._Split, "__init__", replace_second)
    status = ane.prepare_ane_prefill(model, tile = TILE, share = 0.5)
    assert status.layers == 0 and len(built) == 2
    assert all(ane._STATE not in vars(mlp) for mlp in model.layers)
    assert not built[0].bank.users and not built[0].program._finalizer.alive


def test_prepare_cleans_up_on_unexpected_error(monkeypatch):
    model, _ = _stream_model(monkeypatch, 10, 2, 6)
    prepare, init, banks = ane.prepare_ane_prefill, ane._Bank.__init__, []
    monkeypatch.setattr(ane, "prepare_ane_prefill", lambda m: prepare(m, tile = TILE))
    monkeypatch.setattr(ane._Bank, "__init__", lambda self, *args, **kw: (init(self, *args, **kw), banks.append(self))[0])
    monkeypatch.setattr(ane, "_stream_times", Mock(side_effect = [
        RuntimeError("simulated metal failure"), *[{"savings": [[-1, -5], [-1, -5]], "gpu": [10, 20]}] * 20]))
    try:
        with pytest.raises(RuntimeError, match = "simulated metal failure"), ane.ane_prefill_mlp(model, True):
            pass
        assert any(type(b) is ane._Bank for b in banks) and not any(b.users or b.program._finalizer.alive for b in banks)
        assert not any(ane._STATE in vars(m) for m in model.layers)
        assert not getattr(model, "_unsloth_ane_prepared", False) and ane._PREPARED not in vars(model)
        with ane.ane_prefill_mlp(model, True):
            assert sum(ane._STATE in vars(m) for m in model.layers) == 6
        assert model._unsloth_ane_prepared
    finally:
        ane.release_ane_prefill(model)
