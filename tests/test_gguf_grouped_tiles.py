# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.gguf_kernels import ops
from unsloth_zoo.gguf_kernels.formats import GGML_BLOCK, GGMLType as T
from unsloth_zoo.gguf_kernels.testing import random_packed

FORWARD, BACKWARD = True, False
GPU = torch.device("cuda", 0)


@pytest.fixture
def card(monkeypatch):
    def use(arch, on = True):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: arch)
        monkeypatch.setattr(ops, "is_rocm_torch", lambda *a: False)
        monkeypatch.setattr(ops, "_TILES_ON", on)
        monkeypatch.setattr(ops, "_GROUPED_TILE_FAILED", set())
    return use


@pytest.mark.parametrize("arch", sorted({key[:2] for key in ops._GROUPED_TILES}))
def test_measured_cards_have_a_tile_for_mxfp4_and_q4_k(card, arch):
    card(arch)
    for trans_b in (FORWARD, BACKWARD):
        assert ops._grouped_tile(GPU, T.MXFP4, 48, trans_b) is not None
        assert ops._grouped_tile(GPU, T.Q4_K, 40, trans_b) is not None
        assert ops._grouped_tile(GPU, T.MXFP4, 4, trans_b) is None  # writing answers keeps its own rule
        assert ops._grouped_tile(GPU, T.MXFP4, 1000, trans_b) is None


@pytest.mark.parametrize("arch", [(7, 5), (8, 0), (8, 7), (9, 0), (10, 0), (12, 1)])
def test_other_cards_keep_the_general_rule(card, arch):
    card(arch)
    assert all(ops._grouped_tile(GPU, t, rows, d) is None for t in GGML_BLOCK for rows in (8, 24, 48, 96) for d in (FORWARD, BACKWARD))


def test_switch_turns_the_tiles_off(card):
    card((8, 9), on = False)
    assert ops._grouped_tile(GPU, T.MXFP4, 48, FORWARD) is None


def test_table_is_well_formed():
    for key, entries in ops._GROUPED_TILES.items():
        seen = {}
        for over, most, (rows, packed_rows, values, warps, unpacker), types in entries:
            assert 7 <= over < most <= 192
            assert rows in (16, 32, 64, 128) and warps in (4, 8)
            for t in types:
                assert values % GGML_BLOCK[t][0] == 0
                assert (unpacker is not None) == (t in ops._IQ_TYPES or t == T.MXFP4), (key, t)
                assert all(most <= a or over >= b for a, b in seen.setdefault(t, [])), (key, t, "two tiles for the same rows")
                seen[t].append((over, most))


class _Kernel:
    def __init__(self, fits):
        self.fits, self.calls = fits, []

    def __getitem__(self, grid):
        def launch(*args, **config):
            self.calls.append(config)
            if config["BLOCK_N"] > self.fits:
                raise type("OutOfResources", (RuntimeError,), {})("out of resource: shared memory")
        return launch


def _launch(monkeypatch, fits, rows, trans_b = FORWARD, times = 1, offset = 0):
    kernel = _Kernel(fits)
    monkeypatch.setattr(ops, "_tk", SimpleNamespace(mm_kernel = kernel))
    monkeypatch.setattr(ops, "_table", lambda device: None)
    monkeypatch.setattr(ops, "_MM_BLOCK_M_CAP", {}, raising = False)
    monkeypatch.setattr(ops, "_dx_four_warps", lambda *a: False)
    E, N, K = 4, 64, 256
    packed = random_packed(T.MXFP4, E * N, K, seed = 0, special = False)
    if offset:
        buf = torch.empty(packed.numel() + offset, dtype = packed.dtype)
        packed = buf[offset:].view_as(packed).copy_(packed)
    x = torch.zeros(E * rows, K if trans_b else N, dtype = torch.float16)
    out = torch.empty(E * rows, N if trans_b else K, dtype = torch.float16)
    counts = torch.full((E,), rows, dtype = torch.int32)
    for _ in range(times):
        ops._mm_launch(x, packed, T.MXFP4, out, None, counts, E * rows, out.shape[1], x.shape[1], E, N, trans_b, True)
    return kernel.calls


@pytest.mark.parametrize("words", [False, True])
def test_launch_uses_the_measured_tile_and_unpacker(card, monkeypatch, words):
    monkeypatch.setattr(ops, "_MXFP4_WORDS", words)
    card((12, 0))
    rows, packed_rows, values, warps, unpacker = ops._grouped_tile(GPU, T.MXFP4, 48, BACKWARD)
    call, = _launch(monkeypatch, 999, 48, BACKWARD)
    assert (call["BLOCK_M"], call["BLOCK_K"], call["BLOCK_N"], call["num_warps"], call["IQ_GROUPS"]) == (rows, packed_rows, values, warps, unpacker + 2 * words)
    call, = _launch(monkeypatch, 999, 48, BACKWARD, offset = 1)  # not aligned to 4 bytes
    assert call["IQ_GROUPS"] == unpacker
    few = ops._grouped_tile(GPU, T.MXFP4, 24, BACKWARD)  # tiles of 32 rows were not faster
    call, = _launch(monkeypatch, 999, 24, BACKWARD)
    assert (call["BLOCK_M"], call["IQ_GROUPS"]) == (32, few[4])
    card((8, 9))
    call, = _launch(monkeypatch, 999, 48, BACKWARD)
    assert call["BLOCK_M"] == 64 and call["IQ_GROUPS"] <= 2
    card((12, 0), on = False)
    call, = _launch(monkeypatch, 999, 48, BACKWARD)
    assert (call["BLOCK_M"], call["num_warps"], call["IQ_GROUPS"]) == (64, 8, 0)


def test_tile_that_does_not_fit_falls_back_once(card, monkeypatch):
    card((12, 0))
    first = ops._grouped_tile(GPU, T.MXFP4, 24, FORWARD)
    calls = _launch(monkeypatch, first[1] - 1, 24, times = 2)
    assert [c["IQ_GROUPS"] for c in calls] == [first[4], 0, 0]
    assert ops._grouped_tile(GPU, T.MXFP4, 24, FORWARD) is None
    assert ops._grouped_tile(GPU, T.MXFP4, 24, BACKWARD) is not None


@pytest.mark.parametrize("arch", [(8, 6), (8, 9), (12, 0)])
def test_layers_above_the_general_cutoff_stay_on_the_kernel(card, monkeypatch, arch):
    taken = []
    for name, value in (("_grouped_gemv_ok", False), ("_fused_ok", True), ("_fma_dot", False), ("_no_host_sync", False),
                        ("_device_chunks_ok", True), ("_device_chunk_row_cap", None)):
        monkeypatch.setattr(ops, name, lambda *a, value = value: value)
    monkeypatch.setattr(ops, "_GROUPED_ROW_CAPS", {})
    monkeypatch.setattr(ops, "_GROUPED_MAX_ROWS_ENV", None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(ops, "_mm_launch", lambda *a: taken.append("kernel"))
    monkeypatch.setattr(ops, "_grouped_device_chunks", lambda *a: taken.append("chunks"))
    E, N, K, rows, layers = 4, 64, 256, 96, 6
    packed = random_packed(T.MXFP4, E * N, K, seed = 0, special = False)
    counts = torch.full((E,), rows, dtype = torch.int32)

    def step():
        taken.clear()
        for trans_b in [FORWARD] * layers + [BACKWARD] * layers:
            x = torch.zeros(E * rows, K if trans_b else N, dtype = torch.float16)
            ops._grouped_impl(x, packed, T.MXFP4, (E, N, K), counts, trans_b)
        return taken

    card(arch)
    assert step() == ["kernel"] * 2 * layers
    card(arch, on = False)
    assert step() == ["chunks"] * 2 * layers


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("trans_b", [FORWARD, BACKWARD], ids = ["fwd", "dx"])
def test_every_tile_gives_the_general_product(monkeypatch, trans_b, dtype):
    if not (ops._TILES_ON and ops._tensor_core_dot(0)):
        pytest.skip(reason = "needs Triton 3.8 and tensor cores")
    tiles = {(tile, t) for key, entries in ops._GROUPED_TILES.items() if key[2] == trans_b for _, _, tile, types in entries for t in types}
    E, N = 6, 704
    counts = torch.tensor([20, 0, 70, 1, 33, 64], dtype = torch.int32, device = "cuda")
    M = int(counts.sum())
    for t in sorted({t for _, t in tiles}):
        K = 768 if GGML_BLOCK[t][0] == 256 else 704
        packed = random_packed(t, E * N, K, seed = 3, special = False).reshape(E, N, -1).cuda()
        inner, outer = (K, N) if trans_b else (N, K)
        x = torch.randn(M, inner, device = "cuda", dtype = dtype, generator = torch.Generator("cuda").manual_seed(0)) * 0.1

        def product(tile):
            out = torch.full((M, outer), float("nan"), device = "cuda", dtype = dtype)
            ops._mm_launch_tile(x, packed, t, out, None, counts, M, outer, inner, E, N, trans_b, True, tile[0] if tile else 32, tile = tile)
            return out.float()

        want = product(None)
        assert torch.isfinite(want).all() and want.abs().max() > 0
        for tile in sorted((tile for tile, other in tiles if other == t), key = str):
            error = (product(tile) - want).norm() / want.norm()
            assert error < 5e-3, (t, tile, float(error))
