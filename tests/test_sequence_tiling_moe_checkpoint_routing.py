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

"""Tiled MoE inside Unsloth's checkpoint: tile forward (in the replay) and recompute (after it) route alike,
else CheckpointError ("A different number of tensors was saved")."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_moe_gc_torch_checkpoint as H  # noqa: E402

import unsloth_zoo.gradient_checkpointing as GC  # noqa: E402
from unsloth_zoo.sequence_tiling import tiled_call  # noqa: E402
from unsloth_zoo.temporary_patches import moe_gc_keep_base as KB  # noqa: E402
from unsloth_zoo.temporary_patches import moe_lora_fold as LF  # noqa: E402
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG  # noqa: E402
from unsloth_zoo.temporary_patches import moe_utils as MU  # noqa: E402

CHECKPOINTERS = [GC.Unsloth_Gradient_Checkpointer, GC.Unsloth_Offloaded_Gradient_Checkpointer]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in H._ENV + ("UNSLOTH_MOE_DEQUANT_MAX_MB", "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "0")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    monkeypatch.setenv("UNSLOTH_MOE_BACKEND", "grouped_mm")
    monkeypatch.setattr(MU, "_SELECTED_MOE_BACKEND", None)
    MU._TRITON_GROUPED_MM_POLICY.clear()
    KB.KEEP_BASE_STATS.clear()
    KB._ORDER.clear()
    GC.MOE_GC_ROUTING_STATS.clear()
    H.Layer.reroute = None
    yield
    H.Layer.reroute = None
    MU._TRITON_GROUPED_MM_POLICY.clear()
    assert getattr(GC._GC_ROUTING_TLS, "frame", None) is None
    assert not getattr(GC._GC_ROUTING_TLS, "suspended", False)


def _run(device, dtype, tiles, checkpointer, nf4 = False, backwards = 1):
    layers = H._layers(device, dtype, n = 2, nf4 = nf4)
    x = H._x(device, dtype, T = 64).requires_grad_(True)
    h = x
    for layer in layers:
        fn = (lambda hh, layer = layer: tiled_call(layer, hh, n_tiles = tiles)) if tiles > 1 else layer
        h = checkpointer.apply(fn, h) if checkpointer is not None else fn(h)
    loss = (h.float() ** 2).mean()
    for i in range(backwards):
        loss.backward(retain_graph = i + 1 < backwards)
    grads = [x.grad] + [p.grad for p in layers.parameters() if p.requires_grad]
    return loss.detach(), [g.detach().clone() for g in grads]


def _close(a, b, dtype):
    tol = dict(rtol = 1e-5, atol = 1e-6) if dtype == torch.float32 else dict(rtol = 2e-2, atol = 2e-3)
    torch.testing.assert_close(a, b, **tol)


@pytest.mark.parametrize("keep_base", ["1", "0"])
@pytest.mark.parametrize("checkpointer", CHECKPOINTERS)
@pytest.mark.parametrize("device", H.DEVICES)
def test_tiled_moe_inside_unsloth_checkpoint_backward_matches_untiled(monkeypatch, device, checkpointer, keep_base):
    dtype = H._setup(monkeypatch, device)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", keep_base)
    ref_loss, ref_grads = _run(device, dtype, 1, None)
    GC.MOE_GC_ROUTING_STATS.clear()
    loss, grads = _run(device, dtype, 2, checkpointer)
    stats = dict(GC.MOE_GC_ROUTING_STATS)
    _close(loss, ref_loss, dtype)
    assert len(grads) == len(ref_grads)
    for g, r in zip(grads, ref_grads):
        _close(g, r, dtype)
    assert stats.get("stored") == 4 and stats.get("reused") == 8, stats
    assert not stats.get("mismatch") and not stats.get("unmatched"), stats


@pytest.mark.parametrize("checkpointer", CHECKPOINTERS)
def test_tile_recompute_keeps_the_first_pass_routing(monkeypatch, checkpointer):
    # Backward-only rerouting: flipped slots keep the plain run's grads; a shifted set matches the untiled checkpoint.
    dtype = H._setup(monkeypatch, "cpu")
    _, plain = _run("cpu", dtype, 1, None)
    H.Layer.reroute = "flip"
    _, flipped = _run("cpu", dtype, 2, checkpointer)
    for g, r in zip(flipped, plain):
        _close(g, r, dtype)
    H.Layer.reroute = "shift"
    _, untiled = _run("cpu", dtype, 1, checkpointer)
    _, tiled = _run("cpu", dtype, 2, checkpointer)
    for g, r in zip(tiled, untiled):
        _close(g, r, dtype)


def test_second_backward_with_retained_graph(monkeypatch):
    dtype = H._setup(monkeypatch, "cpu")
    _, once = _run("cpu", dtype, 2, GC.Unsloth_Gradient_Checkpointer)
    _, twice = _run("cpu", dtype, 2, GC.Unsloth_Gradient_Checkpointer, backwards = 2)
    for a, b in zip(twice, once):
        _close(a, 2 * b, dtype)


@pytest.mark.skipif(not H._CUDA, reason = "needs CUDA grouped_mm and bitsandbytes")
@pytest.mark.parametrize("checkpointer", CHECKPOINTERS)
def test_tiled_nf4_moe_inside_unsloth_checkpoint(monkeypatch, checkpointer):
    pytest.importorskip("bitsandbytes")
    dtype = H._setup(monkeypatch, "cuda")
    ref_loss, ref_grads = _run("cuda", dtype, 1, None, nf4 = True)
    loss, grads = _run("cuda", dtype, 2, checkpointer, nf4 = True)
    _close(loss, ref_loss, dtype)
    for g, r in zip(grads, ref_grads):
        _close(g, r, dtype)


@pytest.mark.parametrize("checkpointer", CHECKPOINTERS)
@pytest.mark.parametrize("device", H.DEVICES)
def test_tile_recompute_reuses_the_kept_base_outputs(monkeypatch, device, checkpointer):
    # Kept outputs nudged off a recompute's (as bf16-offloaded inputs do): the tile recompute must read them too.
    dtype = H._setup(monkeypatch, device)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "1024")
    store = KB.KeepSlot.store
    monkeypatch.setattr(KB.KeepSlot, "store", lambda self, proj, t: store(self, proj, t * (1 + 2**-4)))
    _, untiled = _run(device, dtype, 1, checkpointer)
    KB.KEEP_BASE_STATS.clear()
    _, tiled = _run(device, dtype, 2, checkpointer)
    stats = dict(KB.KEEP_BASE_STATS)
    assert stats.get("stored", 0) > 0 and not stats.get("missing"), stats
    for g, r in zip(tiled, untiled):
        _close(g, r, dtype)


@pytest.mark.parametrize("checkpointer", CHECKPOINTERS)
def test_nested_tiles_keep_the_kept_base_outputs(monkeypatch, checkpointer):
    # An inner tiled MoE inside an outer tile: both recomputes must read the kept outputs their forwards took.
    dtype = H._setup(monkeypatch, "cpu")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "1024")
    store = KB.KeepSlot.store
    monkeypatch.setattr(KB.KeepSlot, "store", lambda self, proj, t: store(self, proj, t * (1 + 2**-4)))

    def run(tiles):
        l1, l2 = H._layers("cpu", dtype, n = 2)
        x = H._x("cpu", dtype, T = 64).requires_grad_(True)

        def block(hh):
            return tiled_call(l2, l1(hh), n_tiles = tiles) if tiles > 1 else l2(l1(hh))

        fn = (lambda hh: tiled_call(block, hh, n_tiles = tiles)) if tiles > 1 else block
        (checkpointer.apply(fn, x).float() ** 2).mean().backward()
        return [x.grad] + [p.grad for p in (*l1.parameters(), *l2.parameters()) if p.requires_grad]

    untiled = run(1)
    KB.KEEP_BASE_STATS.clear()
    tiled = run(2)
    assert KB.KEEP_BASE_STATS.get("stored", 0) > 0 and not KB.KEEP_BASE_STATS.get("missing"), dict(KB.KEEP_BASE_STATS)
    for g, r in zip(tiled, untiled):
        _close(g, r, dtype)


@pytest.mark.skipif(not H._CUDA, reason = "the LoRA fold needs CUDA Triton grouped GEMM")
@pytest.mark.parametrize("checkpointer", CHECKPOINTERS)
def test_tile_recompute_with_lora_fold_onto_the_kept_base(monkeypatch, checkpointer):
    # The replay folds LoRA into the base it takes, in place: the recompute must start from the untouched kept base.
    dtype = H._setup(monkeypatch, "cuda")
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "1")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "1024")
    MU._TRITON_GROUPED_MM_POLICY.clear()
    if torch.cuda.get_device_capability() < (8, 0) or not MG.triton_grouped_available(torch.device("cuda")):
        pytest.skip("Triton grouped GEMM unavailable")
    _, untiled = _run("cuda", dtype, 1, checkpointer)
    folds = LF.LORA_FOLD_STATS["accumulate"]
    KB.KEEP_BASE_STATS.clear()
    _, tiled = _run("cuda", dtype, 2, checkpointer)
    assert LF.LORA_FOLD_STATS["accumulate"] > folds and not KB.KEEP_BASE_STATS.get("missing"), dict(KB.KEEP_BASE_STATS)
    worst = max(((g.double() - r.double()).norm() / r.double().norm().clamp_min(1e-12)).item()
                for g, r in zip(tiled, untiled))
    assert worst < 2e-2, worst   # bf16 fold rounding ~3e-3; folding LoRA twice gave 0.17
