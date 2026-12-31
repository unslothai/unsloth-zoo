# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The Neural Engine split's host-side fallbacks, without the Neural Engine."""

import os
from types import SimpleNamespace

import pytest
from mlx_simulation import mlx_is_simulated

pytest.importorskip("mlx.core")

from unsloth_zoo.mlx import ane  # noqa: E402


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
