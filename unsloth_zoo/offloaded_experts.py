# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Offloaded MoE experts: small forwards copy only routed rows to GPU scratch, prompts take whole stacks."""

import functools
import inspect
import itertools
import os
import sys
import time

import torch
from unsloth_zoo.out_of_memory import out_of_memory_errors

from unsloth_zoo.temporary_patches.moe_grouped_modulelist import FILL_EXPERTS

__all__ = ["OffloadedExperts", "expert_stacks", "plan_scratch"]

_SERIAL = itertools.count(1)
# An experts module without one of these arguments keeps whole layers streaming.
_ID_ARGS = ("top_k_index", "router_indices", "selected_experts", "topk_indices")
# Smaller per-expert weights (biases, norms) stay on the card with the rest of the layer.
_MIN_STACK_BYTES = 1 << 22
# Pageable host rows are staged here first: the driver's own staging is several times slower.
_STAGING_BYTES = 64 << 20
# Disk reads at once.
_READERS = 8
_BATCH_DISK_READS = os.environ.get("UNSLOTH_DECODE_DISK_BATCH", "1") != "0"
# Rows per card copy: bounds the temporary of a gather.
_CHUNK = 16
# A forward with this many routed (token, expert) pairs per expert takes whole stacks.
_WHOLE_ROUTES = 4
# Decay of an expert's use count, per forward.
_DECAY = 0.98


try:
    import triton
    import triton.language as tl
    if not callable(getattr(triton, "jit", None)) or tuple(map(int, triton.__version__.split(".")[:2])) < (3, 3):
        triton = None
except Exception:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize = ["width"])
    def _expert_cache_copy_kernel(dst, src, pair, width):
        i = tl.program_id(1)
        target = tl.load(pair + i)
        source = tl.load(pair + tl.num_programs(1) + i)
        col = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
        values = tl.load(src + source * width + col, mask = col < width, other = 0)
        tl.store(dst + target * width + col, values, mask = col < width)


def _launch_expert_copy(dst, src, pair):
    width = dst.shape[1]
    _expert_cache_copy_kernel[((width + 1023) // 1024, pair.shape[1])](
        dst, src, pair, width, num_warps = 4, enable_fp_fusion = False,
    )
    torch.autograd.graph.increment_version(dst)


@functools.lru_cache(None)
def _expert_copy_ready(device):
    with torch.inference_mode(False), torch.no_grad():
        src = torch.arange(3 * 1025, device = device).view(3, 1025)
        dst = torch.zeros_like(src)
        pair = torch.tensor([[2, 0], [0, 1]], dtype = torch.int64, device = device)
        try:
            _launch_expert_copy(dst, src, pair)
        except out_of_memory_errors():
            raise
        except Exception:
            return False
        return torch.equal(dst, torch.stack((src[1], torch.zeros_like(src[0]), src[0])))


def _expert_copy_enabled(pair):
    if not pair.is_cuda or triton is None or not sys.platform.startswith("linux") or not torch.version.cuda:
        return False
    from .fake_tensors import dispatch_modes_active, is_cpp_fake_tensor
    return (
        os.environ.get("UNSLOTH_DECODE_EXPERT_COPY", "1").strip().lower() not in ("0", "off", "false", "no")
        and os.environ.get("TRITON_INTERPRET") != "1" and pair.dtype == torch.int64 and 0 < pair.shape[1] <= 65535
        and not torch.compiler.is_compiling() and not torch.jit.is_tracing() and not dispatch_modes_active()
        and not torch._C._is_torch_function_mode_enabled() and not torch._C._are_functorch_transforms_active()
        and not is_cpp_fake_tensor(pair)
    )


def _id_argument(module):
    try:
        names = list(inspect.signature(module.forward).parameters)
    except (TypeError, ValueError):
        return None
    return next(((n, names.index(n)) for n in _ID_ARGS if n in names), None)


def _spec(block, k):
    if isinstance(k, tuple):
        shape, dtype, nbytes = _spec(block, k[0])
        return torch.Size((len(k), *shape)), dtype, len(k) * nbytes
    shape, dtype = torch.Size(block.sig[k][0]), block.sig[k][1]
    return shape, dtype, shape.numel() * dtype.itemsize


def _weights_of(stacks):
    return [i for ks in stacks.values() for k in ks for i in (k if isinstance(k, tuple) else (k,))]


def _rows_by_expert(p, spec, experts):
    """Whether weight p's stored bytes are `experts` equal parts, one after another."""
    stored, _, nbytes = spec
    if not experts or nbytes < _MIN_STACK_BYTES or nbytes % experts:
        return False
    if len(stored) > 1 and stored[0] == experts:
        # A per-expert GGUF `.scale`, read once from the whole stack, cannot be built from routed rows.
        return getattr(p, "packed_format", None) != "gguf" or not p.packed_scales.numel()
    shape = getattr(p, "_original_shape", None)
    state = getattr(p, "quant_state", None)
    # bitsandbytes 4-bit: one flat run of codes, an expert's blocks whole within it.
    return (state is not None and shape is not None and len(shape) == 3 and shape[0] == experts
            and shape.numel() // experts % (2 * getattr(state, "blocksize", 64)) == 0)


def _expert_lists(m):
    spec = m.__dict__.get("_unsloth_moe_spec")
    if spec is not None:
        projs = [[getattr(x, name) for x in m.experts] for name in spec[:3]]
    elif isinstance(getattr(m, "gate_up_projs", None), torch.nn.ModuleList) and _id_argument(m) is not None:
        projs = [m.gate_up_projs, m.down_projs]
    else:
        return []
    lists = [[getattr(p, "base_layer", p)._parameters.get("weight") for p in ps] for ps in projs]
    if spec is None and any(getattr(w, "quant_state", None) is None for ws in lists for w in ws):
        return []   # gpt-oss may run all experts, weighted by 0: stale 4-bit codes stay finite, 16-bit bytes may be NaN
    return lists


def _listed_stacks(block):
    out = {}
    for m in block.modules:
        stacks = [tuple(block.index.get(id(w), -1) for w in ws) for ws in _expert_lists(m)]
        if not stacks or any(-1 in ks or len(set(ks)) != m.num_experts or len({block.sig[k][:2] for k in ks}) != 1
                             or _spec(block, ks)[2] < _MIN_STACK_BYTES or any(k in block.wrapped for k in ks)
                             for ks in stacks):
            continue
        out[m] = stacks
    return out


def expert_stacks(block):
    out = {}
    for m, _, k in block.where:
        experts = getattr(m, "num_experts", None)
        if not isinstance(experts, int) or k in getattr(block, "wrapped", ()) \
                or k in (i for ks in out.values() for i in ks):
            continue
        if _rows_by_expert(block.params[k], _spec(block, k), experts) and _id_argument(m) is not None:
            out.setdefault(m, []).append(k)
    return out or _listed_stacks(block)


def plan_scratch(blocks, stacks, room):
    """({card: 1 or 2 scratch stacks}, {card: cache bytes}, {card: bytes per stack}); None if a card cannot fit one."""
    rest, whole = {}, {}
    for b, s in zip(blocks, stacks):
        taken = set(_weights_of(s))
        rest[b.home] = rest.get(b.home, 0) + sum(_spec(b, k)[2] + 512 for k in range(len(b.params)) if k not in taken)
        whole[b.home] = max(whole.get(b.home, 0), sum(-(-_spec(b, k)[2] // 256) * 256 for ks in s.values() for k in ks))
    left = {d: room.get(d, 0) - rest[d] for d in whole}
    if any(left[d] < n for d, n in whole.items()):
        return None
    count = {d: 1 if left[d] < 2 * n else 2 for d, n in whole.items()}
    return count, {d: left[d] - count[d] * n for d, n in whole.items()}, whole


def _words(t):
    """Widest integer the rows allow: gathers copy element by element."""
    return t.view(torch.int64) if t.shape[1] % 8 == 0 else t


class _HostRows:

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

    def read(self, lo, buf, view):
        # Rows stay in the page cache where the file system has one: free RAM is a second cache behind the card's.
        if self.stays:
            self.store.read(lo, buf, drop = False, view = view)
        else:
            self.store.read(lo, buf)


def _read_jobs(jobs):
    for source, lo, part, view in jobs:
        source.read(lo, part, view)


def _disk():
    from . import block_swap_disk
    return block_swap_disk


def _source(block, k, experts):
    if isinstance(k, tuple):
        return [_source(block, i, 1) for i in k]
    if block.disk is not None:
        ref = block.disk["refs"][k]
        return _DiskRows(ref, ref.nbytes // experts)
    return _HostRows(block.host[k], experts)


def _whole(block, k):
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
        # Bytes the cache may take on a card; the caller replaces it when it knows a generate's other needs.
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
            taken, at = set(_weights_of(s)), 0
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
                    view = raw.view(dtype).view(shape)
                    for i, part in zip(k, view) if isinstance(k, tuple) else ((k, view),):
                        views[i] = part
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
        self.marked = [b.params[k] for b, s in zip(blocks, stacks) for k in _weights_of(s)]
        for p in self.marked:
            p._unsloth_routed_rows_only = True   # a decoded copy of the whole stack must not outlive this
        for entry in self.layers:
            for e in entry:
                if e.argument is None:
                    # A function: deepcopy of the module must not copy this object's streams.
                    e.module.__dict__[FILL_EXPERTS] = lambda ids, e = e: self.fill(e, ids)
                else:
                    self.hooks.append(e.module.register_forward_pre_hook(self._hook(e), with_kwargs = True))

    def many(self, tokens):
        return tokens * self.top_k >= _WHOLE_ROUTES * max(e.experts for entry in self.layers for e in entry)

    def prepare(self, tokens):
        """Call before a generate: a long prompt gets the cache's memory. `tokens` counts all rows."""
        if not self.top_k or self.many(tokens):
            self.drop_cache()

    def make_cache(self):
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
                except out_of_memory_errors():
                    made, slots = None, slots // 2
            self.slots[d] = slots
            if slots:
                for e, cache in zip(mine, made):
                    e.cache, e.owner = cache, np.full(min(slots, e.experts), -1, dtype = np.int64)

    def drop_cache(self):
        self.slots = dict.fromkeys(self.slots, 0)
        for entry in self.layers:
            for e in entry:
                e.slot[:] = -1
                e.cache, e.owner = [], e.owner[:0]
        self.cached = False   # last: make_cache must not replace a cache whose slots still count

    def close(self):
        for h in self.hooks:
            h.remove()
        for p in self.marked:
            p.__dict__.pop("_unsloth_routed_rows_only", None)
        if self.readers is not None:
            self.readers.shutdown(wait = True)
        for entry in self.layers:
            for e in entry:
                e.module.__dict__.pop(FILL_EXPERTS, None)
                e.cache, e.scratch, e.source = [], [], []   # a kept decode graph still refers to the layer
        self.hooks, self.layers, self.views, self.staging, self.readers = [], [], [], None, None

    def _hook(self, e):
        name, position = e.argument

        def hook(module, args, kwargs):
            self.fill(e, args[position] if len(args) > position else kwargs[name])
        return hook

    def enter(self, i, x = None):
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
        return all(e.filled for e in self.layers[i])

    def fill(self, e, ids):
        cut = self.cut
        if cut is None or not torch.cuda.is_current_stream_capturing():
            return self._fill(e, ids)
        # Graph capture ends here: every replay copies the experts it routes to before the next graph.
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
            # Prompt use counts are scaled to match those of later decode steps.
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
        # A generate stopped during the copy must not leave slots that promise weights they do not hold.
        e.owner[slots] = -1
        self._copy(e.cache, slots, e.scratch, miss)
        e.owner[slots], e.slot[miss] = miss, slots
        self.stats["admitted"] += len(miss)

    def _copy(self, dst, to, src, at):
        device = dst[0].device
        pair = torch.from_numpy(self.np.stack((to, at))).to(device, non_blocking = True)
        # Cache and scratch never alias and destination rows are unique, so the parallel copy has no races.
        if _expert_copy_enabled(pair) and all(d.dtype == torch.int64 for d in dst):
            with torch.cuda.device_of(pair):
                if not torch.cuda.is_current_stream_capturing() and _expert_copy_ready(device):
                    for d, s in zip(dst, src):
                        _launch_expert_copy(d, s, pair)
                    self.stats["direct_copies"] = self.stats.get("direct_copies", 0) + len(dst)
                    return
        for d, s in zip(dst, src):
            for a in range(0, pair.shape[1], _CHUNK):
                d.index_copy_(0, pair[0, a:a + _CHUNK], s.index_select(0, pair[1, a:a + _CHUNK]))

    def _read(self, e, miss):
        np = self.np
        reads = []
        for source, card in zip(e.source, e.scratch):
            card = card.view(torch.uint8)
            if isinstance(source, list):
                if isinstance(source[0], _DiskRows):
                    reads += [(source[x], card[x:x + 1], 0) for x in miss.tolist()]
                    continue
                for x in miss.tolist():
                    rows = source[x].rows
                    if not source[x].pinned:
                        rows = self._stage(rows.numel()).view_as(rows).copy_(rows)
                    card[x:x + 1].copy_(rows, non_blocking = True)
            elif isinstance(source, _DiskRows):
                reads += [(source, card, x) for x in miss.tolist()]
            elif source.pinned:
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
            cached = _BATCH_DISK_READS and batch[0][0].stays
            chunk = max(1, len(batch) // _READERS) if cached else 1
            view = memoryview(buf.numpy()) if cached else None
            pool = self._pool()
            jobs, copies = [], []
            try:
                for source, card, x, lo, n, skip in batch:
                    part = buf[at:at + n]
                    at += n
                    row = part[skip:skip + source.row]
                    if cached and source.stays:
                        # Only a raw spill needs the aligned window.
                        start = at - n + skip
                        jobs.append((source, lo + skip, row, view[start:start + source.row]))
                    else:
                        jobs.append((source, lo, part, None))
                    copies.append((card[x], row))
                    if len(jobs) == chunk or at == used:
                        queued.append((pool.submit(_read_jobs, jobs), copies))
                        jobs, copies = [], []
                for done, copies in queued:
                    done.result()
                    for to, part in copies:
                        to.copy_(part, non_blocking = True)
            except BaseException:
                from concurrent.futures import wait
                # An interrupt too: the next batch may get the part of the buffer these readers still write.
                wait([done for done, _ in queued if not done.cancel()])
                raise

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
