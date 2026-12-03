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


"""Fast decode calls BlockSwap.enter / leave instead of the forward hooks. On the disk tier enter must pump the
queue like the training hook does, or each layer's read only starts when that layer blocks on it. The real
DiskTier queue runs here against a clock: a read takes one layer of compute, a card copy 0.3."""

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
    """A read future or a copy event that is done `dur` after it starts."""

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
        clock.now += 1.0   # the layer's compute
    return clock


def test_decode_enter_overlaps_disk_reads_with_compute():
    clock = _decode()
    # Only the first layer waits for its read; without the pump every layer waited (stall 5.0 here, 1.0 with it).
    assert clock.stall <= 1.0, clock.stall
