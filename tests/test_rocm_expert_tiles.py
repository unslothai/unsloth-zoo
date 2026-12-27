# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Radeon R9700 and RX 9070 cards take a measured tile per packed expert format; every other card keeps its rule."""

import contextlib
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from unsloth_zoo import mxfp4_gemm as MX
from unsloth_zoo import rocm_expert_tiles as RT
from unsloth_zoo.gguf_kernels import ops
from unsloth_zoo.gguf_kernels.formats import GGML_BLOCK, GGML_TYPE_NAMES, GGMLType as T
from unsloth_zoo.gguf_kernels.testing import random_packed

GPU = torch.device("cuda", 0)
FORWARD, BACKWARD = True, False
BLOCK = {name: GGML_BLOCK[t][0] for t, name in GGML_TYPE_NAMES.items() if t in GGML_BLOCK}
ROWS = (4, 16, 24, 48, 96, 500)


@pytest.fixture
def card(monkeypatch):
    def use(arch, rocm = True):
        for module in (RT, ops, MX):
            monkeypatch.setattr(module, "is_rocm_torch", lambda *a: rocm)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(gcnArchName = arch))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (12, 0))
        monkeypatch.setattr(RT, "_CARD", {})
        monkeypatch.setattr(ops, "_GROUPED_TILE_FAILED", set())
        monkeypatch.setattr(ops, "_TILES_ON", False)
    return use


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201", "gfx1201:xnack-"])
def test_measured_cards_have_tiles(card, arch):
    card(arch)
    for trans_b in (FORWARD, BACKWARD):
        for rows in ROWS:
            assert ops._grouped_tile(GPU, T.MXFP4, rows, trans_b) is not None
            assert ops._grouped_tile(GPU, T.Q4_K, rows, trans_b) is not None
            assert trans_b == FORWARD or MX._rocm_config(GPU, "mxfp4", rows * 8, 8, trans_b)[0] is not None
    assert MX._rocm_config(GPU, "mxfp4", 48 * 8, 8, FORWARD)[0] is not None


@pytest.mark.parametrize("arch,on", [("gfx1201", True), ("gfx1200", False)])
def test_what_only_the_r9700_was_timed_with(card, arch, on):
    card(arch)
    for name in RT._R9700_ONLY:
        fmt = name if name == "mxfp8" else "gguf"
        found = [RT.rocm_expert_tile(0, fmt, rows, trans_b, name) for trans_b in (FORWARD, BACKWARD) for rows in ROWS]
        # The ternary types have no tile of their own: only the LoRA inside was timed.
        assert any(found) is (on and not name.startswith("TQ")) and RT.rocm_tiles_on(0, name) is on
    assert RT.rocm_tiles_on(0)


def test_radeon_8060s_has_the_gguf_tiles_only(card):
    card("gfx1151")
    here = {(t, rows, d): ops._grouped_tile(GPU, t, rows, d) for t in GGML_BLOCK for rows in ROWS for d in (FORWARD, BACKWARD)}
    assert all(MX._rocm_config(GPU, fmt, rows * 8, 8, d) == (None, False) for fmt in ("mxfp4", "nvfp4", "mxfp8") for rows in ROWS for d in (FORWARD, BACKWARD))
    assert here[T.Q8_0, 24, FORWARD] and not here[T.Q8_0, 48, FORWARD] and here[T.Q8_0, 48, BACKWARD]
    assert not any(ops._rocm_adds_after(GPU, t, rows, d) for t, rows, d in here)
    card("gfx1201")
    assert ops._rocm_adds_after(GPU, T.Q2_K, 8, FORWARD)
    for (t, rows, d), tile in here.items():
        other = ops._grouped_tile(GPU, t, rows, d)
        if tile is None and other is not None:
            assert (t, d) == (T.Q3_K, BACKWARD) and rows <= 16 or (t, d) in {(T.Q8_0, FORWARD), (T.Q2_0, FORWARD), (T.IQ4_XS, FORWARD)} and rows > 32
            continue
        if t == T.MXFP4:
            assert tile[4] in (1, 3) and other[4] in (2, 4) and tile[4] == other[4] - 1
            tile, other = tile[:4] + tile[5:], other[:4] + other[5:]
        assert tile == other


@pytest.mark.parametrize("compiled", [False, True])
def test_two_radeon_chips_in_one_pc_keep_their_own_tiles(card, monkeypatch, compiled):
    card("gfx1151")
    archs = ("gfx1151", "gfx1201")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(gcnArchName = archs[index]))

    def picks(x):
        return x + 1, ops._grouped_tile(x.device, T.MXFP4, 48, FORWARD)[4], ops._grouped_tile(x.device, T.Q8_0, 48, FORWARD) is None

    with FakeTensorMode(allow_non_fake_inputs = True):
        rows = [torch.empty(2, device = f"cuda:{index}") for index in (0, 1)]
    run = torch.compile(picks, backend = "eager", fullgraph = True) if compiled else picks
    for index in (0, 1, 0, 1):
        assert run(rows[index])[1:] == ((1, True), (2, False))[index]


@pytest.mark.parametrize("arch,rocm", [("gfx1100", True), ("gfx1030", True), ("gfx942", True), ("", True), ("", False)])
def test_other_cards_keep_the_general_rule(card, arch, rocm):
    card(arch, rocm)
    for trans_b in (FORWARD, BACKWARD):
        for rows in ROWS:
            assert all(ops._grouped_tile(GPU, t, rows, trans_b) is None for t in GGML_BLOCK)
            assert all(MX._rocm_config(GPU, fmt, rows * 8, 8, trans_b) == (None, False) for fmt in ("mxfp4", "nvfp4", "mxfp8"))


@pytest.mark.parametrize("name,gguf_only", [("UNSLOTH_ROCM_EXPERT_TILES", False), ("UNSLOTH_GGUF_GROUPED_TILES", True)])
def test_switch_brings_the_general_rule_back(card, monkeypatch, name, gguf_only):
    monkeypatch.setenv(name, "0")
    card("gfx1201")
    assert ops._grouped_tile(GPU, T.MXFP4, 48, FORWARD) is None
    assert (MX._rocm_config(GPU, "mxfp4", 400, 8, FORWARD)[0] is None) is not gguf_only


@pytest.mark.parametrize("arch,rocm,on", [("gfx1201", True, True), ("gfx1200", True, ("nvfp4",)), ("gfx1151", True, False), ("", False, True)])
def test_nvfp4_and_mxfp8_kernels_run_on_measured_radeon_cards(card, monkeypatch, arch, rocm, on):
    card(arch, rocm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(MX, "_HAS_TRITON", True)
    monkeypatch.setattr(MX, "_triton_too_old", lambda: False)
    monkeypatch.setattr(MX, "triton", SimpleNamespace(__version__ = "3.8.0"), raising = False)
    probed = []
    monkeypatch.setattr(MX, "_probe_packed", lambda *a: probed.append(a[1]) or True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())
    monkeypatch.setattr(MX, "_PACKED_AVAILABLE", {})
    for fmt in ("nvfp4", "mxfp8"):
        assert MX.packed_grouped_mm_available(GPU, fmt) is (on if isinstance(on, bool) else fmt in on)
    assert probed == (["nvfp4", "mxfp8"] if on is True else list(on or ()))


def test_table_is_well_formed():
    for (fmt, _), entries in RT._TILES.items():
        seen = {}
        for over, most, (rows, packed_rows, values, warps, unpacker, columns_first), *types in entries:
            assert 0 <= over < most
            assert rows in (16, 32, 64, 128, 256) and packed_rows in (16, 32, 64, 128) and warps in (4, 8) and unpacker in (0, 1, 2, 4) and columns_first in (0, 1)
            assert (fmt == "gguf") == bool(types)
            assert fmt == "gguf" or packed_rows % 32 == 0 and values % 32 == 0
            for t in types[0] if types else (fmt,):
                assert fmt != "gguf" or values % BLOCK[t] == 0
                assert all(most <= a or over >= b for a, b in seen.setdefault(t, [])), (fmt, t, "two tiles for the same rows")
                seen[t].append((over, most))


class _Kernel:
    def __init__(self, fits):
        self.fits, self.calls = fits, []

    def __getitem__(self, grid):
        def launch(*args, **config):
            self.calls.append({**config, "grid": grid})
            if config["BLOCK_M"] > self.fits:
                raise type("OutOfResources", (RuntimeError,), {})("out of resource: shared memory")
        return launch


def _gguf_launch(monkeypatch, ggml_type, rows, trans_b, fits = 999):
    kernel = _Kernel(fits)
    monkeypatch.setattr(ops, "_tk", SimpleNamespace(mm_kernel = kernel))
    monkeypatch.setattr(ops, "_table", lambda device: None)
    monkeypatch.setattr(ops, "_MM_BLOCK_M_CAP", {})
    E, N, K = 4, 64, 256
    packed = random_packed(ggml_type, E * N, K, seed = 0, special = False)
    x = torch.zeros(E * rows, K if trans_b else N, dtype = torch.float16)
    out = torch.empty(E * rows, N if trans_b else K, dtype = torch.float16)
    ops._mm_launch(x, packed, ggml_type, out, None, torch.full((E,), rows, dtype = torch.int32),
                   E * rows, out.shape[1], x.shape[1], E, N, trans_b, True)
    return kernel.calls


@pytest.mark.parametrize("trans_b", [FORWARD, BACKWARD])
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.Q5_K, T.MXFP4, T.IQ2_XXS])
def test_launch_takes_the_tile_and_its_unpacker(card, monkeypatch, ggml_type, trans_b):
    card("gfx1201")
    monkeypatch.setattr(ops, "_MXFP4_WORDS", False)  # off on Radeon
    rows, packed_rows, values, warps, unpacker, columns_first = ops._grouped_tile(GPU, ggml_type, 48, trans_b)
    call, = _gguf_launch(monkeypatch, ggml_type, 48, trans_b)
    sides = ("BLOCK_N", "BLOCK_K") if trans_b else ("BLOCK_K", "BLOCK_N")
    assert (call["BLOCK_M"], call[sides[0]], call[sides[1]], call["num_warps"]) == (rows, packed_rows, values, warps)
    pairs = ggml_type in (T.Q4_K, T.Q5_K)
    assert call["PAIR_Q4_K"] is (pairs and bool(unpacker))
    assert call["IQ_GROUPS"] == (0 if pairs else unpacker)
    grid = (-(-4 * 48 // rows) + 4, -(-(64 if trans_b else 256) // call["BLOCK_N"]))
    assert call["grid"] == (grid[::-1] if columns_first else grid)
    assert call.get("N_FIRST", False) is bool(columns_first)


@pytest.mark.parametrize("arch,words,single", [("gfx1201", 4, 2), ("gfx1151", 3, 1)])
@pytest.mark.parametrize("trans_b", [FORWARD, BACKWARD])
def test_mxfp4_blocks_are_read_as_words_only_when_aligned(card, monkeypatch, trans_b, arch, words, single):
    card(arch)
    assert ops._grouped_tile(GPU, T.MXFP4, 24, trans_b)[4] == words
    assert _gguf_launch(monkeypatch, T.MXFP4, 24, trans_b)[0]["IQ_GROUPS"] == words
    monkeypatch.setattr(ops, "_words_aligned", lambda packed: False)
    assert _gguf_launch(monkeypatch, T.MXFP4, 24, trans_b)[0]["IQ_GROUPS"] == single
    monkeypatch.undo()
    card(arch)
    monkeypatch.setenv("UNSLOTH_GGUF_MXFP4_WORDS", "0")
    assert _gguf_launch(monkeypatch, T.MXFP4, 24, trans_b)[0]["IQ_GROUPS"] == single


def test_tile_that_does_not_fit_gives_the_general_rule(card, monkeypatch):
    card("gfx1201")
    rows = ops._grouped_tile(GPU, T.MXFP4, 24, FORWARD)[0]
    calls = _gguf_launch(monkeypatch, T.MXFP4, 24, FORWARD, fits = rows - 1)
    assert len(calls) > 1 and calls[-1]["BLOCK_M"] < rows and calls[-1]["IQ_GROUPS"] == 0


@pytest.mark.parametrize("trans_b", [FORWARD, BACKWARD])
def test_mxfp4_config_puts_the_packed_side_right(card, trans_b):
    card("gfx1201")
    rows, packed_rows, values, warps, split, columns_first = RT.rocm_expert_tile(0, "mxfp4", 48, trans_b)
    config = MX._rocm_config(GPU, "mxfp4", 48 * 8, 8, trans_b)
    assert config == ((rows, *((packed_rows, values) if trans_b else (values, packed_rows)), warps, 3, bool(split)), bool(columns_first))


def test_columns_first_turns_the_grid_unless_it_is_too_long():
    assert MX._ordered((100, 7), True) == ((7, 100), {"N_FIRST": True})
    assert MX._ordered((100, 7), False) == ((100, 7), {"N_FIRST": False})
    assert MX._ordered((1 << 16, 7), True) == ((1 << 16, 7), {"N_FIRST": False})


@pytest.mark.skipif(not MX._HAS_TRITON, reason = "needs Triton")
@pytest.mark.parametrize("arch", ["gfx1201", "gfx1151", ""])
@pytest.mark.parametrize("rows,trans_b", [(2, FORWARD), (48, FORWARD), (48, BACKWARD), (300, FORWARD)])
def test_mxfp4_launch_names_every_argument(card, monkeypatch, arch, rows, trans_b):
    """torch.compile traces these kernels and raises when an argument is left to its default."""
    card(arch, rocm = bool(arch))
    monkeypatch.setattr(MX, "_asm_ok", lambda *a, **k: False)
    monkeypatch.setattr(MX, "_big_tiles", lambda *a: False)
    missing = []

    def launcher(kernel):
        def launch(*args, **options):
            missing.extend(set(kernel.arg_names[len(args):]) - set(options))
        return defaultdict(lambda: launch)

    E, R, G = 4, 128, 2
    blocks, scales = torch.zeros(E, R, G, 16, dtype = torch.uint8), torch.zeros(E, R, G, dtype = torch.uint8)
    x, out = torch.zeros(rows, G * 32 if trans_b else R), torch.zeros(rows, R if trans_b else G * 32)
    MX._launch(x, blocks, scales, torch.full((E,), rows // E, dtype = torch.int32), out, trans_b, None, launcher)
    assert missing == []


@pytest.mark.parametrize("arch,rocm,on", [("gfx1201", True, True), ("gfx1151", True, False), ("", False, True)])
def test_mxfp4_kernels_only_on_measured_radeon_cards(card, monkeypatch, arch, rocm, on):
    card(arch, rocm)
    monkeypatch.setattr(MX, "_AVAILABLE_DTYPE", {})
    monkeypatch.setattr(MX, "_TRACE_AVAILABLE", {})
    monkeypatch.setattr(MX, "_probe_context_ok", lambda device: True)
    monkeypatch.setattr(MX, "mxfp4_grouped_mm_available", lambda device = None: True)
    monkeypatch.setattr(MX, "_probe_dense", lambda device, dtype: True)
    assert MX.mxfp4_gemm_available(GPU) is on
    assert MX.mxfp4_grouped_gemv_available(GPU) is on


def test_single_mxfp4_tile_fits_the_shared_memory_of_a_radeon(card):
    card("gfx1201")
    assert MX._pick_dense_config(37, 160, 96, False, False)[:3] == (64, 32, 128)
    card("", rocm = False)
    assert MX._pick_dense_config(37, 160, 96, False, False)[:3] == (64, 32, 256)


@pytest.mark.parametrize("arch,rows,trans_b,after", [
    ("gfx1201", 128, BACKWARD, True), ("gfx1201", 192, BACKWARD, True), ("gfx1201", 64, BACKWARD, False), ("gfx1201", 256, BACKWARD, False),
    ("gfx1201", 128, FORWARD, False), ("gfx1151", 128, BACKWARD, False), ("", 128, BACKWARD, False),
])
def test_mxfp4_adds_the_lora_after_the_product_where_the_kernel_was_slower(card, monkeypatch, arch, rows, trans_b, after):
    card(arch, rocm = bool(arch))
    monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())
    given = []

    def launch(x, blocks, scales, counts, out, transpose_b, config, launcher, addend = None):
        given.append(addend)
        return out.fill_(1.0) if addend is None else out.copy_(addend).add_(1.0)

    monkeypatch.setattr(MX, "_launch", launch)
    monkeypatch.setattr(MX, "_rocm_adds_after", lambda device, *a, real = MX._rocm_adds_after: real(GPU, *a))
    blocks, scales = torch.zeros(1, 64, 2, 16, dtype = torch.uint8), torch.zeros(1, 64, 2, dtype = torch.uint8)
    x, addend = torch.zeros(rows, 64), torch.full((rows, 64), 2.0)
    y = MX.mxfp4_grouped_mm(x, blocks, scales, torch.tensor([rows]), trans_b, addend = addend)
    assert torch.equal(y, torch.full((rows, 64), 3.0)) and (given == [None]) is after


@pytest.mark.parametrize("arch,rocm", [("gfx1201", True), ("gfx1151", True), ("", False)])
def test_long_batches_are_unpacked_first(card, monkeypatch, arch, rocm):
    from unsloth_zoo import mxfp4_stacked_experts as SX
    from unsloth_zoo.temporary_patches import moe_utils as MU

    card(arch, rocm)
    for module in (SX, MU):
        monkeypatch.setattr(module, "is_rocm_torch", lambda *a: rocm)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "")
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (12, 0)})
    assert MU._mxfp4_auto_max_rows(GPU) == (RT.KERNEL_MAX_ROWS if arch == "gfx1201" else 192 if rocm else 768)
    if rocm:
        assert MX.packed_grouped_mm_max_rows(GPU, "nvfp4") == MX.packed_grouped_mm_max_rows(GPU, "mxfp8") == RT.KERNEL_MAX_ROWS
    monkeypatch.setattr(SX, "is_mxfp4_expert_param", lambda param: True)
    monkeypatch.setattr(SX, "_tracing_or_capturing", lambda device = None: False)
    monkeypatch.setattr(SX, "mxfp4_gemm_available", lambda device, dtype: True)
    fused = lambda rows: SX._fused(SimpleNamespace(is_cuda = True, device = GPU, dtype = torch.bfloat16, shape = (4 * rows, 8)), torch.zeros(4, 1))
    assert fused(511) and fused(512) is not rocm
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "1")
    assert fused(4096)


@pytest.mark.parametrize("arch,capability,swapped_by", [("gfx1201", (12, 0), "N_FIRST"), ("", (8, 6), "ROW_MAP"), ("", (8, 9), "ROW_MAP"), ("", (12, 0), "ROW_MAP")])
def test_columns_first_and_the_row_map_never_swap_the_grid_twice(card, monkeypatch, arch, capability, swapped_by):
    card(arch, rocm = bool(arch))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(ops, "_ROW_MAP", True)  # also on Radeon, where it is off, so that only the launch keeps them apart
    monkeypatch.setattr(ops, "_ROW_MAP_MIN", 0)
    monkeypatch.setattr(ops, "_table", lambda device: None)
    mm, rows = _Kernel(999), _Kernel(999)
    monkeypatch.setattr(ops, "_tk", SimpleNamespace(mm_kernel = mm, grouped_rows_kernel = rows))
    E, N, K, per = 32, 64, 256, 48
    packed = random_packed(T.Q4_K, E * N, K, seed = 0, special = False)
    x, out = torch.zeros(E * per, N, dtype = torch.float16), torch.empty(E * per, K, dtype = torch.float16)
    ops._mm_launch(x, packed, T.Q4_K, out, None, torch.full((E,), per, dtype = torch.int32), E * per, K, N, E, N, BACKWARD, True)
    call, = mm.calls
    assert {name for name in ("N_FIRST", "ROW_MAP") if call.get(name)} == {swapped_by}
    assert call["grid"] == (-(-K // call["BLOCK_N"]), -(-E * per // call["BLOCK_M"]) + E)
    assert len(rows.calls) == (swapped_by == "ROW_MAP")


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason = "needs a Radeon")
@pytest.mark.parametrize("rows", [1, 48, 700])
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.MXFP4, T.Q8_0])
def test_product_and_gradient_take_the_same_side(monkeypatch, ggml_type, rows):
    """Forward and backward on the card, with the tiles on and off: which launches had a measured tile."""
    E, N, K = 8, 256, 512
    launches, real = [], ops._mm_launch_tile

    def spy(*args, tile = None, **kwargs):
        launches.append((args[11], tile is not None))
        return real(*args, tile = tile, **kwargs)

    monkeypatch.setattr(ops, "_mm_launch_tile", spy)
    monkeypatch.setattr(ops, "_grouped_row_cap", lambda *a: 1 << 30)
    packed = random_packed(ggml_type, E * N, K, seed = 0, special = False).reshape(E, N, -1).cuda()
    counts = torch.full((E,), rows, dtype = torch.int32, device = "cuda")
    seen = {}
    if not (RT._card(0) and ops._grouped_tile(torch.device("cuda", 0), ggml_type, rows, FORWARD)):
        pytest.skip("no measured tile here")
    for on in (True, False):
        monkeypatch.setattr(RT, "_CARD", {} if on else {0: False})
        x = torch.randn(E * rows, K, generator = torch.Generator().manual_seed(0)).to("cuda", torch.bfloat16).requires_grad_()
        launches.clear()
        y = ops.gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
        y.backward(torch.ones_like(y))
        assert list(dict.fromkeys(launches)) == [(FORWARD, on), (BACKWARD, on)]  # the general rule tries a smaller tile where one does not fit
        seen[on] = y.detach().float(), x.grad.float()
    for a, b in zip(seen[True], seen[False]):
        assert (a - b).norm() < 0.01 * b.norm()
