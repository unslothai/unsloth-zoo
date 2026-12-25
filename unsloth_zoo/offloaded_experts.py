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
"""Routed experts of offloaded MoE layers for one generate: `offload_layers` keeps every layer's other weights on the
card, and each forward reads only the experts its tokens are routed to, from a cache in GPU memory or from host RAM.

The layers share two scratch stacks of the full size on the card, by turns, or one where two do not fit. A hook in front
of each experts module copies the routed rows to their own positions in one, so every backend reads the stack as usual;
the other rows are stale and no token is routed to them. A forward of many tokens (a prompt) is routed to nearly every
expert: it takes whole stacks, with two scratch stacks the next layer's while this one runs. A prompt needs the most
memory, so the cache is made for the first small forward after it, in what is free then."""

import inspect
import itertools
import time

import torch

__all__ = ["OffloadedExperts", "expert_stacks", "plan_scratch"]

_SERIAL = itertools.count(1)
# Names of the experts forward's (tokens, k) expert ids. An experts module without one keeps whole layers streaming.
_ID_ARGS = ("top_k_index", "router_indices", "selected_experts", "topk_indices")
# Smaller per-expert weights (biases, norms) stay on the card with the rest of the layer.
_MIN_STACK_BYTES = 1 << 22
# Pageable host rows are gathered here first: the driver's own staging copies them several times slower.
_STAGING_BYTES = 64 << 20
# Disk reads at once.
_READERS = 8
# Rows per card copy: bounds the temporary of a gather.
_CHUNK = 16
# A forward with this many routed (token, expert) pairs per expert takes whole stacks.
_WHOLE_ROUTES = 4
# How fast an expert's use count fades, per forward.
_DECAY = 0.98


def _id_argument(module):
    """(name, position) of the expert ids in this experts module's forward, else None."""
    try:
        names = list(inspect.signature(module.forward).parameters)
    except (TypeError, ValueError):
        return None
    return next(((n, names.index(n)) for n in _ID_ARGS if n in names), None)


def _spec(block, k):
    """(shape, dtype, bytes) of weight k as the block stores it."""
    shape, dtype = torch.Size(block.sig[k][0]), block.sig[k][1]
    return shape, dtype, shape.numel() * dtype.itemsize


def _rows_by_expert(p, spec, experts):
    """Whether weight p's stored bytes are `experts` equal parts, one after another."""
    stored, _, nbytes = spec
    if not experts or nbytes < _MIN_STACK_BYTES or nbytes % experts:
        return False
    if len(stored) > 1 and stored[0] == experts:
        # A per-expert scale read from the whole stack once (GGUF `.scale`) cannot be built from routed rows.
        return getattr(p, "packed_format", None) != "gguf" or not p.packed_scales.numel()
    shape = getattr(p, "_original_shape", None)
    state = getattr(p, "quant_state", None)
    # bitsandbytes 4-bit: one flat run of codes, an expert's blocks whole within it.
    return (state is not None and shape is not None and len(shape) == 3 and shape[0] == experts
            and shape.numel() // experts % (2 * getattr(state, "blocksize", 64)) == 0)


def expert_stacks(block):
    """{experts module: [index of its stacks in block.params]}: what one forward can read by routed expert."""
    out = {}
    for m, _, k in block.where:
        experts = getattr(m, "num_experts", None)
        if not isinstance(experts, int) or k in (i for ks in out.values() for i in ks):
            continue
        if _rows_by_expert(block.params[k], _spec(block, k), experts) and _id_argument(m) is not None:
            out.setdefault(m, []).append(k)
    return out


def plan_scratch(blocks, stacks, room):
    """({card: scratch stacks}, {card: bytes left for the cache}, {card: bytes of one scratch stack}): two stacks where
    `room` ({card: bytes}) has them, else one, which only prompts notice: no layer's stacks load ahead of it.
    None when a card has no room for one."""
    rest, whole = {}, {}
    for b, s in zip(blocks, stacks):
        taken = {k for ks in s.values() for k in ks}
        rest[b.home] = rest.get(b.home, 0) + sum(_spec(b, k)[2] + 512 for k in range(len(b.params)) if k not in taken)
        whole[b.home] = max(whole.get(b.home, 0), sum(-(-_spec(b, k)[2] // 256) * 256 for k in taken))
    left = {d: room.get(d, 0) - rest[d] for d in whole}
    if any(left[d] < n for d, n in whole.items()):
        return None
    count = {d: 1 if left[d] < 2 * n else 2 for d, n in whole.items()}
    return count, {d: left[d] - count[d] * n for d, n in whole.items()}, whole


def _words(t):
    """`t` (rows, bytes) in the widest integer its rows allow: gathers copy element by element."""
    return t.view(torch.int64) if t.shape[1] % 8 == 0 else t


class _HostRows:
    """A stack's rows in host RAM."""

    def __init__(self, t, experts):
        self.rows = t.reshape(-1).view(torch.uint8).view(experts, -1)
        self.pinned = t.is_pinned()


class _DiskRows:
    """A stack's rows in the spill file, or in the checkpoint itself."""

    def __init__(self, ref, row):
        self.store, self.offset, self.row = ref.store, ref.offset, row
        self.stays = isinstance(ref.store, _disk().CheckpointRegion)

    def window(self, expert):
        """(first byte, bytes) to read for this row, both aligned, and where the row starts in it."""
        at = self.offset + expert * self.row
        lo = at - at % _disk().ALIGN
        return lo, _disk()._round_up(at - lo + self.row), at - lo

    def read(self, lo, buf):
        # Kept in the page cache where the file system has one: free RAM is a second cache behind the card's.
        self.store.read(lo, buf, drop = False) if self.stays else self.store.read(lo, buf)


def _disk():
    from . import block_swap_disk
    return block_swap_disk


def _source(block, k, experts):
    if block.disk is not None:
        ref = block.disk["refs"][k]
        return _DiskRows(ref, ref.nbytes // experts)
    return _HostRows(block.host[k], experts)


def _whole(block, k):
    """Weight k on the block's card."""
    if block.disk is None:
        return block.host[k].to(block.home, copy = True, non_blocking = True)
    shape, dtype, nbytes = _spec(block, k)
    ref, raw = block.disk["refs"][k], torch.empty(nbytes, dtype = torch.uint8, device = block.home)
    _disk().read_into(ref.store, ref.offset, nbytes, raw)
    return raw.view(dtype).view(shape)


class _Layer:
    __slots__ = ("module", "argument", "experts", "source", "scratch", "cache", "slot", "owner", "count",
                 "filled", "row_bytes", "whole", "home")


class OffloadedExperts:
    """Built by BlockSwap.lift_experts; `close` undoes it. `room`: {card: bytes it may take in all}."""

    def __init__(self, blocks, room, stacks):
        import numpy as np
        self.np = np
        self.blocks, self.layers, self.hooks = blocks, [], []
        self.streams = {b.home: b.streams[b.home] for b in blocks}
        self.stats = dict.fromkeys(("forwards", "whole", "hits", "misses", "bytes", "admitted", "ids_s", "copy_s"), 0)
        self.staging, self.staged, self.readers = None, 0, None
        self.top_k = 0   # known once a forward ran
        self.serial = next(_SERIAL)
        self.cut = None   # set while a decode step is captured
        self.views = []
        plan = plan_scratch(blocks, stacks, room)
        if plan is None:
            raise MemoryError("no room for the experts' scratch stack")
        self.scratch_stacks, left, whole = plan
        self.per_slot = {}   # a card with only dense layers is not in it
        for b, s in zip(blocks, stacks):
            for m, ks in s.items():
                self.per_slot[b.home] = self.per_slot.get(b.home, 0) + sum(
                    _spec(b, k)[2] // m.num_experts for k in ks)
        # Bytes the cache may take on a card now: the caller replaces it when it knows what else a generate needs.
        self.spare = left.get
        self.slots, self.cached, self.prompt_peak = dict.fromkeys(whole, 0), False, 0
        scratch = {d: [torch.empty(n, dtype = torch.uint8, device = d) for _ in range(self.scratch_stacks[d])]
                   for d, n in whole.items()}
        self.following, turn, last = {}, 0, None   # layer with experts -> the next one
        for i, (b, s) in enumerate(zip(blocks, stacks)):
            if s:
                if turn and self.scratch_stacks[b.home] > 1:
                    self.following[last] = i
                last, turn = i, turn + 1
            views = [None] * len(b.params)
            taken, at = {k for ks in s.values() for k in ks}, 0
            for k in range(len(b.params)):
                if k not in taken:
                    views[k] = _whole(b, k)
            entry = []
            for m, ks in s.items():
                n, e = m.num_experts, _Layer()
                e.module, e.argument, e.experts = m, _id_argument(m), n
                e.source, e.scratch, e.cache, e.row_bytes = [], [], [], []
                for k in ks:
                    shape, dtype, nbytes = _spec(b, k)
                    raw = scratch[b.home][turn % self.scratch_stacks[b.home]][at:at + nbytes]
                    at += -(-nbytes // 256) * 256
                    views[k] = raw.view(dtype).view(shape)
                    row = nbytes // n
                    e.source.append(_source(b, k, n))
                    e.scratch.append(_words(raw.view(n, row)))
                    e.row_bytes.append(row)
                e.home = b.home
                e.slot = np.full(n, -1, dtype = np.int64)   # expert -> its slot in the cache
                e.owner = np.full(0, -1, dtype = np.int64)  # slot -> expert
                e.count = np.zeros(n, dtype = np.float64)
                e.filled, e.whole = False, None
                entry.append(e)
            self.layers.append(entry)
            self.views.append(views)
        self.first = next(e for entry in self.layers for e in entry)
        self.marked = [b.params[k] for b, s in zip(blocks, stacks) for ks in s.values() for k in ks]
        for p in self.marked:
            p._unsloth_routed_rows_only = True   # a decoded copy of the whole stack must not outlive this
        for entry in self.layers:
            for e in entry:
                self.hooks.append(e.module.register_forward_pre_hook(self._hook(e), with_kwargs = True))

    def many(self, tokens):
        """Whether a forward of `tokens` is routed to nearly every expert."""
        return tokens * self.top_k >= _WHOLE_ROUTES * max(e.experts for entry in self.layers for e in entry)

    def prepare(self, tokens):
        """Before a generate whose prompt has `tokens` in all rows: a long one gets the cache's memory."""
        if not self.top_k or self.many(tokens):
            self.drop_cache()

    def make_cache(self):
        """The most used experts of every layer stay on the card from here on, as many as `spare` lets."""
        np = self.np
        self.cached = True
        for d in self.slots:
            self.prompt_peak = max(self.prompt_peak, torch.cuda.max_memory_allocated(d))
        torch.cuda.empty_cache()
        for d in self.per_slot:
            mine = [e for entry in self.layers for e in entry if e.home == d]
            slots = max(0, int(self.spare(d) // self.per_slot[d]))
            while slots:
                try:
                    with torch.inference_mode(False):
                        made = [[_words(torch.empty((min(slots, e.experts), row), dtype = torch.uint8, device = d))
                                 for row in e.row_bytes] for e in mine]
                    break
                except torch.cuda.OutOfMemoryError:
                    made, slots = None, slots // 2
            self.slots[d] = slots
            if slots:
                for e, cache in zip(mine, made):
                    e.cache, e.owner = cache, np.full(min(slots, e.experts), -1, dtype = np.int64)

    def drop_cache(self):
        self.cached = False
        self.slots = dict.fromkeys(self.slots, 0)
        for entry in self.layers:
            for e in entry:
                e.cache, e.owner = [], e.owner[:0]
                e.slot[:] = -1

    def close(self):
        for h in self.hooks:
            h.remove()
        for p in self.marked:
            p.__dict__.pop("_unsloth_routed_rows_only", None)
        if self.readers is not None:
            self.readers.shutdown(wait = True)
        for entry in self.layers:
            for e in entry:
                e.cache, e.scratch, e.source = [], [], []   # a kept decode graph still refers to the layer
        self.hooks, self.layers, self.views, self.staging, self.readers = [], [], [], None, None

    def _hook(self, e):
        name, position = e.argument

        def hook(module, args, kwargs):
            self.fill(e, args[position] if len(args) > position else kwargs[name])
        return hook

    def enter(self, i, x = None):
        """Before layer i runs on hidden states `x`."""
        entry = self.layers[i]
        for e in entry:
            e.filled = False
        if i == 0:
            # An interrupted forward's stacks are stale, and their copies may still be writing the scratch.
            for b, layer in zip(self.blocks, self.layers):
                for e in layer:
                    if e.whole is not None:
                        torch.cuda.current_stream(b.home).wait_event(e.whole)
                        e.whole = None
        tokens = x.shape[:-1].numel() if isinstance(x, torch.Tensor) and x.dim() > 1 else 0
        if not entry or not self.top_k:
            return   # the first layer of the first forward tells
        if not self.many(tokens):
            return
        self._fetch_whole(i)
        for e in entry:
            torch.cuda.current_stream(self.blocks[i].home).wait_event(e.whole)
        if i in self.following:
            self._fetch_whole(self.following[i])

    def _fetch_whole(self, i):
        """Start copying layer i's whole stacks, beside what the card runs now."""
        device = self.blocks[i].home
        entry = [e for e in self.layers[i] if e.whole is None]
        if not entry:
            return
        stream = self.streams[device]
        stream.wait_stream(torch.cuda.current_stream(device))   # the layer before the running one has read it
        with torch.cuda.stream(stream), torch.no_grad():
            for e in entry:
                hit = self.np.flatnonzero(e.slot >= 0)
                if len(hit):
                    self._copy(e.scratch, hit, e.cache, e.slot[hit])
                miss = self.np.flatnonzero(e.slot < 0)
                if len(miss):
                    self._read(e, miss)
                self.stats["bytes"] += len(miss) * sum(e.row_bytes)
                e.whole = stream.record_event()

    def served(self, i):
        """Whether layer i's experts were asked for before they ran."""
        return all(e.filled for e in self.layers[i])

    def fill(self, e, ids):
        """Copy the experts in `ids` to their rows of the scratch stack."""
        cut = self.cut
        if cut is None or not torch.cuda.is_current_stream_capturing():
            return self._fill(e, ids)
        # A decode step being captured: its graph ends here, and every replay copies the experts it routes to before
        # the next graph. `ids` stays referenced, so the graphs' memory keeps it.
        cut(lambda: self._fill(e, ids))

    @torch.no_grad()
    def _fill(self, e, ids):
        np = self.np
        if e is self.first and not self.cached and self.top_k and not self.many(ids.numel() // self.top_k):
            self.make_cache()
        if torch.compiler.is_compiling():
            raise RuntimeError("Unsloth: offloaded experts are read eagerly.")
        start = time.perf_counter()
        self.top_k = ids.shape[-1]
        used = ids.detach().reshape(-1).cpu().numpy().astype(np.int64)
        used = np.bincount(used[(used >= 0) & (used < e.experts)], minlength = e.experts)   # past the end: a masked token
        read = time.perf_counter()
        want = np.flatnonzero(used)
        slots = e.slot[want]
        hit, miss = want[slots >= 0], want[slots < 0]
        if e.whole is not None:
            # A prompt says which experts its text uses: how often each was picked, on the scale of the later steps.
            e.count = e.count * _DECAY + np.minimum(used * (e.experts / max(1, used.sum())), 4.0)
            e.whole, e.filled = None, True
            if len(miss) and len(e.owner):
                self._admit(e, miss)
            self.stats["whole"] += 1
            return
        e.count *= _DECAY
        e.count[want] += 1
        if len(miss):
            self._read(e, miss)
        if len(hit):
            self._copy(e.scratch, hit, e.cache, e.slot[hit])
        if len(miss) and len(e.owner):
            self._admit(e, miss)
        e.filled = True
        s = self.stats
        s["forwards"] += 1
        s["hits"] += len(hit)
        s["misses"] += len(miss)
        s["bytes"] += len(miss) * sum(e.row_bytes)
        s["ids_s"] += read - start
        s["copy_s"] += time.perf_counter() - read

    def _admit(self, e, miss):
        """Keep the most used of the experts just read, in free slots or in place of less used ones."""
        np = self.np
        miss = miss[np.argsort(-e.count[miss], kind = "stable")]
        order = np.where(e.owner >= 0, e.count[e.owner], -1.0)
        slots = np.argsort(order, kind = "stable")[:len(miss)]
        miss = miss[:len(slots)]
        better = e.count[miss] > order[slots]
        miss, slots = miss[better], slots[better]
        if not len(miss):
            return
        old = e.owner[slots]
        e.slot[old[old >= 0]] = -1
        e.owner[slots], e.slot[miss] = miss, slots
        self._copy(e.cache, slots, e.scratch, miss)
        self.stats["admitted"] += len(miss)

    def _copy(self, dst, to, src, at):
        device = dst[0].device
        pair = torch.from_numpy(self.np.stack((to, at))).to(device, non_blocking = True)
        for d, s in zip(dst, src):
            for a in range(0, pair.shape[1], _CHUNK):
                d.index_copy_(0, pair[0, a:a + _CHUNK], s.index_select(0, pair[1, a:a + _CHUNK]))

    def _read(self, e, miss):
        """The rows of `miss` from RAM or disk into the scratch stacks."""
        np = self.np
        reads = []
        for source, card in zip(e.source, e.scratch):
            card = card.view(torch.uint8)
            if isinstance(source, _DiskRows):
                reads += [(source, card, x) for x in miss.tolist()]
            elif source.pinned:
                # Neighbours in one copy.
                for run in np.split(miss, np.flatnonzero(np.diff(miss) != 1) + 1):
                    a, b = int(run[0]), int(run[-1]) + 1
                    card[a:b].copy_(source.rows[a:b], non_blocking = True)
            else:
                row = source.rows.shape[1]
                for part in np.array_split(miss, -(-len(miss) * row // (_STAGING_BYTES // 2))):
                    buf = self._stage(len(part) * row).view(len(part), row)
                    torch.index_select(source.rows, 0, torch.from_numpy(part), out = buf)
                    for j, x in enumerate(part.tolist()):
                        card[x].copy_(buf[j], non_blocking = True)
        while reads:
            batch, used = [], 0
            while reads and (not batch or used + reads[-1][0].window(reads[-1][2])[1] <= _STAGING_BYTES // 2):
                source, card, x = reads.pop()
                lo, n, skip = source.window(x)
                batch.append((source, card, x, lo, n, skip))
                used += n
            buf, at, queued = self._stage(used), 0, []
            for source, card, x, lo, n, skip in batch:
                part = buf[at:at + n]
                at += n
                queued.append((self._pool().submit(source.read, lo, part), card[x], part[skip:skip + source.row]))
            for done, to, part in queued:
                done.result()
                to.copy_(part, non_blocking = True)

    def _pool(self):
        if self.readers is None:
            from concurrent.futures import ThreadPoolExecutor
            self.readers = ThreadPoolExecutor(max_workers = _READERS, thread_name_prefix = "unsloth_experts")
        return self.readers

    def _drain(self):
        """The copies queued from the staging buffer, which all cards share, are done."""
        for device, stream in self.streams.items():
            torch.cuda.current_stream(device).synchronize()
            stream.synchronize()

    def _stage(self, nbytes):
        room = _disk()._round_up(nbytes)
        if self.staging is None or room > self.staging[1].numel():
            self._drain()
            with torch.inference_mode(False):   # the reader threads write it, outside inference mode
                self.staging, self.staged = _disk()._aligned_empty(max(_STAGING_BYTES, nbytes), pin = True), 0
        if self.staged + room > self.staging[1].numel():
            self._drain()
            self.staged = 0
        a, self.staged = self.staged, self.staged + room
        return self.staging[1][a:a + nbytes]

    def report(self):
        seen = self.stats["hits"] + self.stats["misses"]
        return dict(self.stats, slots = max(self.slots.values(), default = 0),
                    hit_rate = round(self.stats["hits"] / max(1, seen), 4))
