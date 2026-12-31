# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The Neural Engine split's host-side fallbacks, without the Neural Engine."""

import os
from types import SimpleNamespace

import pytest
from mlx_simulation import mlx_is_simulated

pytest.importorskip("mlx.core")

from unsloth_zoo.mlx import ane  # noqa: E402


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
    clock, order, y = [0], [], ane.mx.zeros(1)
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


def test_failed_prepare_can_be_retried(monkeypatch):
    model = ane.nn.Module()
    calls = []

    def prepare(m):
        calls.append(m)
        if len(calls) == 1:
            raise RuntimeError("preparation interrupted")
        return ane.AnePrefillStatus(0)

    monkeypatch.setattr(ane, "prepare_ane_prefill", prepare)
    with pytest.raises(RuntimeError, match = "interrupted"), ane.ane_prefill_mlp(model, True):
        pass
    with ane.ane_prefill_mlp(model, True):
        assert calls == [model, model]


@pytest.mark.skipif(mlx_is_simulated(), reason = "Requires real MLX quantized projections")
def test_failed_remainder_eval_does_not_claim_a_bank_user(monkeypatch):
    mlp = SimpleNamespace(**{
        name: ane.nn.QuantizedLinear(128, 128, bias = False, bits = 4)
        for name in ("gate_proj", "up_proj", "down_proj")
    })
    sources = [tuple(ane._weak_source(*s) for s in ane._sources(mlp))]
    bank = SimpleNamespace(users = 1, program = SimpleNamespace(request = lambda *args: None), sources = sources)

    def fail(*args):
        raise RuntimeError("remainder failed")

    monkeypatch.setattr(ane.mx, "eval", fail)
    with pytest.raises(RuntimeError, match = "remainder failed"):
        ane._Split(mlp, 64, 64, SimpleNamespace(input = None, output = None), bank)
    assert bank.users == 1


@pytest.mark.skipif(mlx_is_simulated(), reason = "Requires real MLX dtype views")
@pytest.mark.parametrize("rows", [63, 64])
def test_merge_rejects_nonfinite_partial_before_returning(rows):
    mx = ane.mx
    partial = mx.ones((32, rows), mx.float16)
    y = mx.ones((rows, 32), mx.bfloat16)
    assert mx.array_equal(ane._merge(y, partial), y + y).item()
    partial[-1, -2] = -float("inf")
    with pytest.raises(ane.AneError, match = "non-finite"):
        ane._merge(y, partial)


@pytest.mark.skipif(mlx_is_simulated(), reason = "Requires real MLX dtype views")
def test_overlap_needs_equal_output_before_timing(monkeypatch, tmp_path):
    mx = ane.mx
    monkeypatch.setattr(ane, "_CACHE_PATH", str(tmp_path / "cache.json"))
    times = iter([10, 8])
    monkeypatch.setattr(ane, "_median_ms", lambda f, **kw: (mx.eval(f()), next(times))[1])

    class Split:
        tile = 64
        rest = [SimpleNamespace(dtype = mx.float16)]
        drift = True

        def __call__(self, x, halves = None):
            return x + 1 if halves is not None and self.drift else x

    proj = ane.nn.QuantizedLinear(64, 64, bias = False, bits = 4)
    split = Split()
    assert not ane._overlap_wins(split, proj, False, "different")
    split.drift = False
    assert ane._overlap_wins(split, proj, True, "same")


@pytest.mark.skipif(mlx_is_simulated(), reason = "Requires MLX quantization and Hadamard transforms")
def test_short_program_reuses_the_full_tiles_quantized_weights():
    mlp = SimpleNamespace(**{
        name: ane.nn.QuantizedLinear(256, 256, bias = False, bits = 4)
        for name in ("gate_proj", "up_proj", "down_proj")
    })
    layers, sources = [(mlp, 128)], [ane._sources(mlp)]
    full, weights = ane._bank_program(layers, 64, sources)
    assert full.count(" = quantize(") == 1
    both, shared = ane._bank_program(layers, 64, sources, short = True)
    assert shared == weights
    assert full.count("func procedure") == 1 and both.count("func procedure") == 2
    assert "procedure001<ios18>(tensor<fp16, [1, 256, 1, 32]>" in both
    assert both.count(" = quantize(") == 2


def test_an_unwritable_calibration_cache_is_skipped(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setattr(ane, "_CACHE_PATH", str(blocker / "cache.json"))
    ane._store_cache("k", {"share": 0.5})
    assert ane._load_cache() == {}


def test_a_prepare_that_raises_ane_error_reports_failed_and_attaches_nothing(monkeypatch):
    def broken(*_a):
        raise ane.AneError("IOSurfaceCreate failed")

    monkeypatch.setattr(ane, "_prepare", broken)
    model = type("M", (), {})()
    status = ane.prepare_ane_prefill(model)
    assert (status.layers, status.code) == (0, "failed") and model.__dict__[ane._PREPARED] is status


def test_no_prepare_runs_after_an_evaluation_timed_out(monkeypatch):
    monkeypatch.setattr(ane, "available", lambda: True)
    monkeypatch.setattr(ane.mx, "default_device", lambda: ane.mx.gpu)
    monkeypatch.setattr(ane, "_ABANDONED", [object()])
    assert ane._prepare(object(), 64, None).code == "timed_out"


def test_the_directory_lock_does_not_follow_a_planted_symlink(tmp_path):
    target = tmp_path / "victim"
    target.write_text("keep")
    os.symlink(target, tmp_path / "dir.lock")
    with pytest.raises(OSError):
        with ane._directory_lock(str(tmp_path / "dir")):
            pass
    assert target.read_text() == "keep"
    with ane._directory_lock(str(tmp_path / "other")):
        pass


def test_every_owner_of_a_program_directory_keeps_it_until_the_last_releases(tmp_path):
    directory = tmp_path / "program"
    owners = []
    for _ in range(2):
        program = ane.Program.__new__(ane.Program)
        program.directory = str(directory)
        owners.append(program._mark())
    ane._release_directory(str(directory), owners[0])
    assert directory.is_dir()
    ane._release_directory(str(directory), owners[1])
    assert not directory.exists()
