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

"""The block swap host arena is page-locked in block-aligned pieces when the platform refuses one cudaHostRegister
that large (Windows refuses single registrations past a few GiB), instead of dropping to pageable copies.
CPU only: cudaHostRegister is faked and refuses sizes above a cap."""

import importlib.util
import os
import sys
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dspec = importlib.util.spec_from_file_location(
    "unsloth_zoo.block_swap_disk", os.path.join(_HERE, "unsloth_zoo", "block_swap_disk.py"))
_dmod = importlib.util.module_from_spec(_dspec)
_dspec.loader.exec_module(_dmod)
sys.modules.setdefault("unsloth_zoo.block_swap_disk", _dmod)
_spec = importlib.util.spec_from_file_location(
    "block_swap_register_pieces_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

BLOCK = 1024


class _Block:
    def __init__(self, n):
        self.sizes = {"cpu": n}
        self.disk = None

    def nbytes(self):
        return sum(self.sizes.values())

    def pack(self, regions):
        for r in regions.values():
            r.fill_(7)


class _Swap:
    """The attributes _pack_registered reads, for a plain all-host-RAM swap of equal blocks."""

    def __init__(self, n_blocks, block = BLOCK):
        self.blocks = [_Block(block) for _ in range(n_blocks)]
        self._vram, self._to_spill, self._compress = set(), set(), False
        self._disk_tier, self._chunks, self.pinned_bytes, self.depth = None, [], 0, 1

    def _off_host(self, k):
        return False

    def _to_disk(self, k, b):
        return False

    def _release(self, b):
        pass

    def _publish_packed(self, k):
        pass


@pytest.fixture
def cudart(monkeypatch):
    """Fake runtime refusing any single registration above `state.cap` bytes; tracks live registrations."""
    state = types.SimpleNamespace(cap = None, live = {}, calls = [])

    def register(ptr, n, flags):
        state.calls.append(n)
        if state.cap is not None and n > state.cap:
            return 2  # cudaErrorMemoryAllocation
        state.live[ptr] = n
        return 0

    def unregister(ptr):
        return 0 if state.live.pop(ptr, None) is not None else 712

    fake = types.SimpleNamespace(cudaHostRegister = register, cudaHostUnregister = unregister)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_mod, "_consume_cuda_error", lambda: None)
    monkeypatch.setattr(_mod, "_PINNED_MEMORY_AVAILABLE", True)
    monkeypatch.setattr(_mod, "_pin_budget", lambda: 1 << 40)
    monkeypatch.setattr(_mod, "_host_swaps", lambda: False)
    monkeypatch.delenv("UNSLOTH_DISABLE_PINNED_MEMORY", raising = False)
    # The first piece tried after a refusal (4 GiB in production), scaled to these KiB blocks.
    monkeypatch.setattr(_mod, "_REGISTER_PIECE", 4 * BLOCK, raising = False)
    return state


def _pack(n_blocks):
    swap = _Swap(n_blocks)
    assert _mod.BlockSwap._pack_registered(swap) is True
    return swap


def _ranges(state, arena):
    base = arena.data_ptr()
    return sorted((p - base, p - base + n) for p, n in state.live.items())


def test_one_registration_when_the_platform_accepts_it(cudart):
    swap = _pack(6)
    assert cudart.calls == [6 * BLOCK]
    assert swap.pinned_bytes == 6 * BLOCK and _mod._PINNED_MEMORY_AVAILABLE


def test_a_refused_large_registration_is_split_into_block_aligned_pieces(cudart):
    cudart.cap = 2 * BLOCK + 100
    swap = _pack(7)
    arena = swap._chunks[0]
    assert swap.pinned_bytes == 7 * BLOCK
    assert _mod._PINNED_MEMORY_AVAILABLE
    ranges = _ranges(cudart, arena)
    # Contiguous, every cut on a block end, none above the cap.
    assert ranges[0][0] == 0 and ranges[-1][1] == 7 * BLOCK
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert all(s % BLOCK == 0 and e % BLOCK == 0 and e - s <= cudart.cap for s, e in ranges)


def test_a_block_refused_alone_keeps_the_whole_block_prefix(cudart):
    swap = _Swap(5)
    swap.blocks[3].sizes = {"cpu": 3 * BLOCK}
    cudart.cap = 2 * BLOCK
    assert _mod.BlockSwap._pack_registered(swap) is True
    assert swap.pinned_bytes == 3 * BLOCK
    assert _ranges(cudart, swap._chunks[0])[-1][1] == 3 * BLOCK


def test_pieces_are_unregistered_with_the_arena(cudart):
    cudart.cap = 2 * BLOCK
    swap = _pack(6)
    assert len(cudart.live) == 3
    for c in swap._chunks:
        if isinstance(c, _mod._Registered):
            c.__del__()
    assert cudart.live == {}


def test_nothing_registrable_latches_pageable(cudart):
    cudart.cap = BLOCK // 2
    swap = _pack(4)
    assert swap.pinned_bytes == 0 and cudart.live == {}
    assert not _mod._PINNED_MEMORY_AVAILABLE
