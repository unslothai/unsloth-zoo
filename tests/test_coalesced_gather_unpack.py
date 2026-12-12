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

"""_gather_bucket pack + unpack rebuild every sharded tensor bitwise, for any world size, shard dim,
short last shard and empty ranks. The collective is simulated in one process (no torch.distributed)."""

import importlib.util
import pathlib

import pytest
import torch

_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "coalesced_gather.py"
_spec = importlib.util.spec_from_file_location("_cg_unpack", _PATH)
cg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg)


class _Shard:
    def __init__(self, full, dim, world, rank):
        self.shape, self.dtype = full.shape, full.dtype
        chunk = cg._chunk(full.shape[dim], world)
        start = min(rank * chunk, full.shape[dim])
        size = max(0, min(chunk, full.shape[dim] - start))
        self._local = full.narrow(dim, start, size)

    def to_local(self):
        return self._local


class _Dist:
    """all_gather_into_tensor: rank r's send buffers were recorded in a first pass."""

    def __init__(self, sends):
        self.sends = sends

    def all_gather_into_tensor(self, recv, send, group = None):
        if self.sends is None:
            self.recorded = send.clone()
            recv.zero_()
        else:
            recv.copy_(torch.cat(self.sends))


def _bucket(fulls, world, rank):
    items, row = [], 0
    for i, (full, dim) in enumerate(fulls):
        shape = list(full.shape)
        padded = shape[:dim] + [cg._chunk(shape[dim], world)] + shape[dim + 1:]
        nbytes = full.element_size()
        for s in padded:
            nbytes *= s
        items.append((i, _Shard(full, dim, world, rank), dim, padded, row, nbytes))
        row += -(-nbytes // cg._ALIGN) * cg._ALIGN
    return {"world": world, "coord": rank, "device": torch.device("cpu"), "row": row, "items": items,
            "group": None}


def _gather(fulls, world):
    sends = []
    for rank in range(world):
        d = _Dist(None)
        cg._gather_bucket(d, _bucket(fulls, world, rank), [None] * len(fulls))
        sends.append(d.recorded)
    outs = []
    for rank in range(world):
        out = [None] * len(fulls)
        cg._gather_bucket(_Dist(sends), _bucket(fulls, world, rank), out)
        outs.append(out)
    return outs


def _raw(t):
    return t.contiguous().view(-1).view(torch.uint8)


def _make(shape, dtype, g):
    if dtype.is_floating_point:
        return torch.randn(shape, generator = g).to(dtype)
    return torch.randint(-100, 100, shape, generator = g).to(dtype)


@pytest.mark.parametrize("world", [1, 2, 3, 4, 8])
def test_unpack_bitwise(world):
    g = torch.Generator().manual_seed(world)
    dtypes = [torch.float32, torch.bfloat16, torch.float16, torch.int8, torch.float64]
    # Short last shards (5 over 4), empty ranks (1 or 3 over 8), odd byte sizes so segments get alignment holes.
    shapes = [((5, 3), 0), ((1, 7), 0), ((4, 9), 1), ((3,), 0), ((33, 5), 1), ((2, 3, 7), 2), ((9, 2, 3), 1),
              ((16, 4), 0), ((7, 1, 3), 0)]
    fulls = []
    for k, (shape, dim) in enumerate(shapes):
        dt = dtypes[k % len(dtypes)]
        fulls.append((_make(shape, dt, g), dim))
    # A transposed (non-contiguous) source shard.
    fulls.append((_make((6, 5), torch.float32, g).t(), 0))
    for out in _gather(fulls, world):
        for o, (f, _) in zip(out, fulls):
            assert o.dtype == f.dtype and o.shape == f.shape and o.is_contiguous()
            assert torch.equal(_raw(o), _raw(f))
