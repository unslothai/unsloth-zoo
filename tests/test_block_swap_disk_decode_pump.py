# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


"""Simulated clock: a read takes one layer of compute, a card copy 0.3."""

import importlib.util
import os
import sys
import types
from collections import deque

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dspec = importlib.util.spec_from_file_location(
    "unsloth_zoo.block_swap_disk", os.path.join(_HERE, "unsloth_zoo", "block_swap_disk.py"))
_dmod = importlib.util.module_from_spec(_dspec)
_dspec.loader.exec_module(_dmod)
sys.modules.setdefault("unsloth_zoo.block_swap_disk", _dmod)
_spec = importlib.util.spec_from_file_location(
    "block_swap_decode_pump_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


class _Clock:
    def __init__(self):
        self.now, self.stall = 0.0, 0.0

    def until(self, end):
        if self.now < end:
            self.stall += end - self.now
            self.now = end


class _Done:

    def __init__(self, clock, dur):
        self.clock, self.end = clock, clock.now + dur

    def done(self):
        return self.clock.now >= self.end

    query = done

    def result(self):
        self.clock.until(self.end)

    synchronize = result


def _decode(n_layers = 16, depth = 2, read = 1.0, copy = 0.3):
    clock = _Clock()
    tier = _dmod.DiskTier.__new__(_dmod.DiskTier)
    tier.free, tier.slot_done = deque(range(2)), [None, None]
    tier.waiting, tier.inflight, tier.orphans, tier.wait_ms = deque(), deque(), [], 0.0

    def start(block, sid):
        block.stage, block.disk_futs = sid, [_Done(clock, read)]
        tier.inflight.append(block)

    def copy_to_card(block):
        tier.slot_done[block.stage] = _Done(clock, copy)
        tier.free.append(block.stage)
        block.stage = block.disk_futs = None
        block.disk_state = 0

    tier._start, tier._copy_to_card = start, copy_to_card
    blocks = []
    for _ in range(n_layers):
        b = types.SimpleNamespace(disk_state = 0, fetched = False, stage = None, disk_futs = None)
        b.wait = (lambda b: lambda: tier.complete(b))(b)
        blocks.append(b)

    def fetch(b, steal = False):
        if not b.fetched:
            b.fetched, b.disk_state = True, 1
            tier.submit(b)

    sw = _mod.BlockSwap.__new__(_mod.BlockSwap)
    sw.blocks, sw.pos, sw.depth, sw._disk_tier = blocks, {i: i for i in range(n_layers)}, depth, tier
    sw._fetch = fetch
    for b in blocks[:depth]:
        fetch(b)
    for i in range(n_layers):
        sw.enter(i)
        clock.now += 1.0
    return clock


def test_decode_enter_overlaps_disk_reads_with_compute():
    clock = _decode()
    # Only the first layer waits for its read.
    assert clock.stall <= 1.0, clock.stall
