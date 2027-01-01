# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Keeps frozen ops' outputs in host RAM for the checkpoint replay; training_step must call step_begin."""

__all__ = ["KEPT_OUTPUT_STATS", "LINEARS", "LINEAR_MIN_INPUTS", "MICRO_BATCHES", "keep", "layers_offloaded", "linear_kind", "nf4_kind", "replaying", "reset_kept_outputs", "step_begin", "take", "training_ended"]

import collections
import functools
import os
import platform
import sys
import time
import weakref

import torch
from unsloth_zoo.out_of_memory import out_of_memory_errors

KEPT_OUTPUT_STATS = collections.Counter()
# Time saved per byte, best first. linear: a packed base layer (wide: more outputs than inputs).
_KINDS = ("experts", "linear", "expert_gate_up", "linear_wide", "linear_attention", "nf4_narrow", "nf4_wide")
_NF4_KINDS = ("nf4_narrow", "nf4_wide")
_LINK_FULL = 0.15                        # share of a step spent waiting for weights
_SWAPS = weakref.WeakSet()
LINEARS = [False]
LINEAR_MIN_INPUTS = 1024                 # below, copying an output costs as much as computing it
_RAM_MARGIN = 2 << 30                    # left free beside block_swap's system reserve
_VRAM_MARGIN = 256 << 20
_TIMED_STEPS, _NOISY_STEPS = 3, 8        # noisy: the first differ by more than _QUIET, or the lengths do
_QUIET = 0.05
_LOCKING_STEPS = 8                       # at most so many steps of a set are not timed because they page-locked blocks
# Set by the trainer. The last micro-batch before an update also pays for the optimizer, so the trial times all of them together.
MICRO_BATCHES = [1]


@functools.lru_cache(maxsize = None)
def measured_platform():
    """Windows, WSL, ROCm and several cards or processes are unmeasured and need UNSLOTH_GC_KEEP_OUTPUTS=1."""
    if sys.platform != "linux" or "microsoft" in platform.release().lower():
        return False
    if (os.environ.get("WORLD_SIZE") or "1").strip() != "1":
        return False
    from .rocm_build import is_rocm_torch
    return not is_rocm_torch(torch) and torch.cuda.device_count() == 1


def _trimmed(seconds):
    """Drops the slowest quarter: pauses of the system."""
    return sorted(seconds)[:len(seconds) - len(seconds) // 4]


def _alike(samples):
    """Whether these (seconds, tokens, sum of the micro-batches' squared tokens) are of about one length."""
    tokens = [s[1] for s in samples]
    return max(tokens) <= (1 + _QUIET) * min(tokens)


def _enough(samples):
    if len(samples) < _TIMED_STEPS:
        return False
    seconds = [s[0] / s[1] for s in samples]
    return _alike(samples) and max(seconds) <= (1 + _QUIET) * min(seconds) or len(samples) >= _NOISY_STEPS


def _fitted_gain(before, after):
    """_gain for steps of different lengths: one curve of the length for both sides, and what the second one saves.
    The chance is infinite where their lengths cannot be compared."""
    both = before + after
    longest = max(s[1] for s in both)
    distinct = shortest = 0   # groups of about one length, each counted from its shortest
    for n in sorted(s[1] for s in both):
        if n > (1 + _QUIET) * shortest:
            distinct, shortest = distinct + 1, n
    rows = []
    for i, (_, tokens, squares) in enumerate(both):
        n = tokens / longest
        rows.append([1.0, n] + [squares / longest ** 2] * (distinct > 2) + [-1.0 * (i >= len(before)), -n * (i >= len(before))])
    x, y = (torch.tensor(v, dtype = torch.float64, device = "cpu") for v in (rows, [s[0] for s in both]))
    scaled = x / y[:, None]   # errors as shares of a step
    ones = torch.ones_like(scaled[:, :1])
    weight = ones
    for _ in range(30):   # least absolute errors: a pause of the system does not bend the curve
        fit = torch.linalg.lstsq(scaled * weight, ones * weight, driver = "gelsd").solution
        off = scaled @ fit - ones
        weight = off.abs().clamp(min = 1e-4).rsqrt()
    usual = off.abs().median()
    kept = (-off[:, 0] <= max(4 * float(usual), 0.02)).nonzero()[:, 0]   # `off` < 0: slower than the curve
    a, b = scaled[kept], ones[kept]
    inverse = torch.linalg.pinv(a.T @ a, hermitian = True)
    fit = inverse @ (a.T @ b)
    left = len(kept) - int(torch.linalg.matrix_rank(a))
    if left < 2 or min(int((kept < len(before)).sum()), int((kept >= len(before)).sum())) < 2:
        return 0.0, float("inf")
    spread = float(((a @ fit - b) ** 2).sum()) / left
    ran = [s[1] for s in before]
    ours = [i for i, s in enumerate(both) if i >= len(before) and min(ran) <= 1.25 * s[1] and s[1] <= 1.25 * max(ran)]
    if not ours:
        return 0.0, float("inf")   # lengths the other side never ran
    ours = x[ours]
    whole, saved = ours.sum(0), -ours.sum(0)
    whole[-2:] = 0
    saved[:-2] = 0
    saved = saved / float(whole @ fit[:, 0])
    if float((saved - inverse @ (a.T @ (a @ saved))).norm()) > 1e-4 * float(saved.norm()):
        return 0.0, float("inf")
    return float(saved @ fit[:, 0]), 2.5 * (spread * float(saved @ inverse @ saved)) ** 0.5


def _gain(before, after):
    """(share of a step saved, how much of that chance alone can explain)."""
    if not _alike(before + after):
        return _fitted_gain(before, after)
    before, after = ([s[0] / s[1] for s in samples] for samples in (before, after))
    before, after = _trimmed(before), _trimmed(after)
    means, share = [], 0.0
    for seconds in (before, after):
        means.append(sum(seconds) / len(seconds))
        share += sum((s / means[-1] - 1) ** 2 for s in seconds) / (len(seconds) - 1) / len(seconds)
    return 1 - means[1] / means[0], 2.5 * share ** 0.5


def _setting():
    value = os.environ.get("UNSLOTH_GC_KEEP_OUTPUTS", "auto").strip().lower()
    if value in ("0", "false", "no", "off"):
        return "off"
    if value in ("1", "true", "yes", "on"):
        return "on"
    return "auto" if measured_platform() else "off"


def _waited_ms():
    from .block_swap_layer_major import swap_totals
    return sum((swap_totals(swap) or {}).get("stall_ms", 0.0) for swap in list(_SWAPS))


def _swap_used():
    try:
        import psutil
        return psutil.swap_memory().used
    except Exception:
        return 0


class _Cuda:
    def __init__(self):
        self._streams = {}

    def usable(self, t):
        return t.is_cuda and t.is_contiguous()

    def capturing(self):
        """A captured CUDA graph would replay one step's copies for ever."""
        return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()

    def _stream(self, device, way):
        stream = self._streams.get((device.index, way))
        if stream is None:
            stream = self._streams[(device.index, way)] = torch.cuda.Stream(device = device)
        return stream

    def take(self, t):
        from .saved_attention import _take_block
        block, ready, epoch = _take_block(t.device.index, t.numel() * t.element_size(), True)
        return None if block is None else (block, ready, epoch)

    def give(self, device, block, event, epoch):
        # __del__ may run in the garbage collector while this thread holds the pool's lock: only queue the block.
        from .saved_attention import _HOST_RETURNS
        _HOST_RETURNS.append((device.index, block, event, epoch))

    def to_host(self, t, host, ready):
        stream = self._stream(t.device, "out")
        stream.wait_stream(torch.cuda.current_stream(t.device))
        if ready is not None:
            stream.wait_event(ready)   # the block's last reader
        with torch.cuda.stream(stream):
            host.copy_(t, non_blocking = True)
            event = torch.cuda.Event()
            event.record(stream)
        return event

    def to_card(self, host, device, after):
        # Allocated on the compute stream, which reads it; the copy waits for the block's earlier users there.
        x = torch.empty(host.shape, dtype = host.dtype, device = device)
        stream = self._stream(device, "in")
        stream.wait_stream(torch.cuda.current_stream(device))
        if after is not None:
            stream.wait_event(after)
        with torch.cuda.stream(stream):
            x.copy_(host, non_blocking = True)
            event = torch.cuda.Event()
            event.record(stream)
        return x, event

    def wait(self, device, event):
        if event is not None:
            torch.cuda.current_stream(device).wait_event(event)

    def free_vram(self, device):
        free, _ = torch.cuda.mem_get_info(device)
        return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)

    def peak_over_now(self, device):
        return torch.cuda.max_memory_allocated(device) - torch.cuda.memory_allocated(device)

    def free_ram(self):
        from .block_swap import _host_free, _local_world_size
        from .saved_attention import host_pool_bytes
        return (_host_free()[1] - _RAM_MARGIN) // _local_world_size() + host_pool_bytes()

    def spare_ram(self):
        from .memory_budget import spare_host_ram_bytes
        from .saved_attention import host_pool_bytes
        return spare_host_ram_bytes(held = host_pool_bytes(self.block_bytes))

    def block_bytes(self, nbytes):
        """Bytes torch pins for an output: the next power of two, or exact above the allocator's threshold."""
        from .gradient_checkpointing import _pinned_block_bytes
        from .saved_attention import _bucket_bytes
        return _pinned_block_bytes(_bucket_bytes(nbytes))

    def idle_pool(self):
        from .saved_attention import host_pool_bytes
        return host_pool_bytes()


_DEVICE = _Cuda()


class _Saved:
    __slots__ = ("host", "block", "epoch", "event", "device", "x", "ready", "source", "__weakref__")

    def __init__(self, t, taken):
        self.block, ready, self.epoch = taken
        self.host = self.block[:t.numel() * t.element_size()].view(t.dtype).view(t.shape)
        self.device, self.x, self.ready = t.device, None, None
        self.event = _DEVICE.to_host(t, self.host, ready)
        self.source = t

    def retire(self):
        """Orders the compute stream after the copy out, so the source's memory may be reused."""
        if self.source is not None:
            _DEVICE.wait(self.device, self.event)
            self.source = None

    def load(self):
        if self.x is None:
            self.x, self.ready = _DEVICE.to_card(self.host, self.device, self.event)
            self.event = self.ready

    def read(self):
        self.load()
        _DEVICE.wait(self.device, self.ready)
        x, self.x, self.ready = self.x, None, None   # a retained graph's next backward loads it again
        return x

    def __del__(self):
        if sys.is_finalizing():
            return   # CUDA may be gone
        try:
            if self.source is not None:
                self.retire()
            if self.x is not None:
                _DEVICE.wait(self.device, self.ready)   # never read: its memory is still being written
            block, self.block, self.host = self.block, None, None
            if block is not None:
                _DEVICE.give(self.device, block, self.event, self.epoch)
        except Exception:
            pass


class _Kept:
    __slots__ = ("entries", "cursor", "pass_key", "previous", "loaded", "nbytes", "layer", "asked", "__weakref__")

    def __init__(self, previous, layer = 0):
        self.layer, self.asked = layer, collections.Counter()   # asked: not the cursor, which goes back per tile
        self.entries, self.cursor, self.pass_key = {}, collections.Counter(), None
        self.loaded, self.nbytes = False, collections.Counter()
        self.previous = previous if previous is not None else lambda: None

    def tensors(self):
        return [s for calls in self.entries.values() for _, saved in calls for s in saved or ()]

    def retire(self):
        for saved in self.tensors():
            saved.retire()

    def replayed(self):
        unread = {(self.layer, kind, i) for kind, calls in self.entries.items() for i in range(self.asked[kind], len(calls))}
        if not unread <= _STATE.unread:
            _STATE.unread |= unread
            _STATE.recount = True

    def load(self):
        if self.loaded:
            return
        self.loaded = True
        for saved in self.tensors():
            try:
                saved.load()
            except out_of_memory_errors():
                # Speculative: read() loads what is missing.
                KEPT_OUTPUT_STATS["load_oom"] += 1
                _STATE.load_oom = True
                return


def _frame():
    gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    frame = gc._current_routing_frame(create = True) if gc is not None else None
    return (None, False) if frame is None else (frame, frame.replaying)


class _Used(collections.Counter):
    """Bytes of each kind in one forward of `tokens` tokens."""
    tokens = 0


class _State:
    def __init__(self):
        self.phase, self.steps, self.last = "off", 0, None
        self.plain_s, self.kept_s = [], []
        self.waited, self.plain_wall = 0.0, 0.0
        self.allowed, self.best = _KINDS, None   # best: (its timed steps, kinds)
        self.want, self.limit, self.used = {}, {}, _Used()
        self.locking, self.locked_steps = False, 0
        self.plain_from, self.restarts = 0, 0
        self.layer = collections.Counter()   # most bytes of each kind in one layer
        self.layers, self.unread, self.recount = 0, set(), False
        self.kinds = None                # those the card has room for, once sized
        self.tokens, self.sized_for = 0, 0   # this step's, and the most a step ran without kept outputs
        self.fresh, self.load_oom = True, False
        self.swap_low = None
        self.part = [0.0, 0, 0, 0]       # seconds, tokens, their squares and micro-batches of the sample being timed
        self.newest, self.pending = None, collections.deque()

    def forward_begins(self, device):
        self.fresh = False
        # Outputs grow with the tokens: a step after a shorter one needs more than that one did.
        grows = max(self.tokens / self.used.tokens, 1) if self.used.tokens else 1
        self.want, self.used = {k: int(n * grows) for k, n in self.used.items()}, _Used()
        self.used.tokens = self.tokens
        self.newest = None
        self.pending.clear()
        self.limit = {}
        if self.tokens > 1.05 * self.sized_for:
            # Runs without kept outputs once: its peak then says what fits beside it.
            if self.sized_for and any(self.layer[k] for k in _NF4_KINDS):
                _free_pool()   # too small for this length, yet still page-locked: the RAM rule would count them as reusable
            self.sized_for, self.kinds = self.tokens, None
        elif self.phase in ("fill", "kept", "on"):
            self.limit = self._limits(device)
        self.layers = 0
        if self.recount:
            self.layer, self.recount = collections.Counter(), False

    def _limits(self, device):
        if self.kinds is None:
            # Room beside a step's own peak for two layers' outputs: awaiting copy in forward, loaded in backward.
            room = _DEVICE.free_vram(device) - _DEVICE.peak_over_now(device) - _VRAM_MARGIN
            self.kinds = tuple(k for k in self.allowed if self.layer[k])
            while self.kinds and 2 * sum(self.layer[k] for k in self.kinds) > room:
                KEPT_OUTPUT_STATS["vram_short"] += 1
                self.kinds = self.kinds[:-1]
        if self.load_oom:
            self.kinds, self.load_oom = self.kinds[:-1], False
        # Page-locked blocks push other memory to swap, which then wrongly counts as free RAM.
        swapped = _swap_used()
        self.swap_low = swapped if self.swap_low is None else min(self.swap_low, swapped)
        if swapped > self.swap_low:
            KEPT_OUTPUT_STATS["swapped_most"] = max(KEPT_OUTPUT_STATS["swapped_most"], swapped - self.swap_low)
        room, limits = int(_DEVICE.free_ram()) - (swapped - self.swap_low), {}
        nf4 = any(kind in _NF4_KINDS for kind in self.kinds)
        quarter, taken = int(_DEVICE.spare_ram()) - (swapped - self.swap_low) if nf4 else 0, 0
        for kind in self.kinds:
            # A batch may take a quarter more than the last did for its length; pooled blocks are at most an eighth larger.
            limits[kind] = max(0, min(room * 8 // 9, self.want.get(kind, 0) * 5 // 4))
            locked = limits[kind] * 9 // 8
            if kind in _NF4_KINDS:
                locked = max(locked, self.want.get((kind, "locked"), 0))
                if locked > quarter - taken:
                    limits[kind] = locked = 0
            room -= limits[kind] * 9 // 8
            taken += locked
        if not any(limits.values()):
            self.kinds = ()   # the next step turns it off
            _free_pool()
        elif sum(limits[k] for k in limits) < sum(self.want.get(k, 0) for k in limits) \
                and _DEVICE.idle_pool() > sum(limits.values()) * 5 // 4:
            # Idle blocks past the new limit stay page-locked until freed.
            KEPT_OUTPUT_STATS["ram_returned"] += 1
            _free_pool()
        return limits

    def _sample(self, last):
        """(seconds, tokens, squared tokens) of as many micro-batches as one update has, None until they have run."""
        if last is None:
            return None
        part = self.part = [a + b for a, b in zip(self.part, (*last, last[1] ** 2, 1))]
        if part[3] < MICRO_BATCHES[0]:
            return None
        self.part = [0.0, 0, 0, 0]
        return tuple(part[:3])

    def step_begins(self, last):
        """`last`: (seconds, tokens) of the step that has just run."""
        self.steps += 1
        before, sample = self.phase, self._sample(last)
        if self.swap_low is None:
            self.swap_low = _swap_used()
        forced = _setting() == "on"
        if self.phase == "off" and self.steps == 1:
            self.phase = "warmup"
        elif self.phase == "warmup":
            if forced or self.steps >= (3 if MICRO_BATCHES[0] == 1 else 2 * MICRO_BATCHES[0] + 1):
                self.phase = "fill" if forced else "plain"
                self.waited = 0.0 if forced else _waited_ms()
        elif self.phase == "plain":
            if sample is not None:
                self.plain_s.append(sample)
            self.plain_wall += last[0] if last is not None else 0.0
            if _enough(self.plain_s):
                self.phase = "fill"
                if _waited_ms() - self.waited > _LINK_FULL * 1e3 * self.plain_wall:
                    KEPT_OUTPUT_STATS["link_full"] += 1
                    self.allowed = tuple(k for k in self.allowed if k not in _NF4_KINDS)
            elif self.steps - self.plain_from > 12 * MICRO_BATCHES[0]:
                self.phase = "off"   # no token counts to time steps by
        elif self.phase == "fill" and self.limit:
            self.phase = "on" if forced else "kept"   # the step before page-locked its blocks: not timed
        elif self.phase == "kept":
            if self.locking and self.locked_steps < _LOCKING_STEPS:
                # Its new blocks serve the later steps of this length.
                self.locked_steps += sample is not None
            elif sample is not None and self.limit:
                self.kept_s.append(sample)
            self.locking = self.locking and sample is None
            if self.kinds and _enough(self.kept_s):
                self._timed()
        if self.kinds == () and self.phase != "off":
            self.phase = "off"
            _free_pool()
        if self.phase != before:
            self.part = [0.0, 0, 0, 0]
            self.locking = False

    def _again(self):
        """The lengths moved on during the trial: it starts again with them."""
        self.restarts += 1
        self.phase, self.plain_from = "plain", self.steps
        self.plain_s, self.kept_s, self.best, self.kinds, self.locked_steps = [], [], None, None, 0
        self.waited, self.plain_wall = _waited_ms(), 0.0

    def _timed(self):
        others = [self.plain_s] + ([] if self.best is None else [self.best[0]])
        if self.restarts < 2 and any(_gain(other, self.kept_s)[1] == float("inf") for other in others):
            return self._again()
        better = self.best is None
        if not better:
            gain, chance = _gain(self.best[0], self.kept_s)
            better = gain > max(0.005, chance)
        nf4 = self.kinds[-1] in _NF4_KINDS
        if self.best is not None and self.best[1][-1] in _NF4_KINDS and not nf4:
            # The 4-bit products stay only if they beat the set that runs without them.
            gain, chance = _gain(self.kept_s, self.best[0])
            better = gain <= max(0.005, chance)
        if better:
            self.best = (self.kept_s, self.kinds)
        if len(self.kinds) > 1 and (better or nf4):
            self.kinds, self.kept_s, self.phase, self.locked_steps = self.kinds[:-1], [], "fill", 0
            return
        samples, self.kinds = self.best
        self.allowed = self.kinds
        KEPT_OUTPUT_STATS["ns_per_token_before"] = round(min(s[0] / s[1] for s in self.plain_s) * 1e9)
        KEPT_OUTPUT_STATS["ns_per_token_kept"] = round(min(s[0] / s[1] for s in samples) * 1e9)
        gain, chance = _gain(self.plain_s, samples)
        self.phase = "on" if gain > max(0.01, chance) else "off"
        if self.phase == "off":
            _free_pool()


def _free_pool():
    try:
        from . import gradient_checkpointing as gc
        from .saved_attention import release_saved_attention_host_pool
        release_saved_attention_host_pool()
        with gc._PINNED_LOCK:
            gc._empty_host_cache()   # torch keeps released blocks page-locked: without this no RAM comes back
    except Exception:
        pass


_STATE = _State()


def reset_kept_outputs():
    global _STATE
    _STATE = _State()
    KEPT_OUTPUT_STATS.clear()


def training_ended():
    global _STATE
    if _STATE.steps:
        _STATE = _State()
        _free_pool()


def step_begin(tokens = None, clock = time.perf_counter):
    """Before each training step, with the tokens it will run."""
    if _setting() == "off":
        return
    now, state, last = clock(), _STATE, None
    if state.last is not None and state.last[1]:
        last = (now - state.last[0], state.last[1])
    state.step_begins(last)
    state.last, state.tokens = (now, tokens), tokens or 0
    state.fresh = True   # the next op opens a new forward


def replaying():
    return _frame()[1]


def layers_offloaded(swap = None):
    LINEARS[0] = _setting() != "off"
    if swap is not None:
        _SWAPS.add(swap)


def nf4_kind(outputs, inputs):
    if not LINEARS[0] and _setting() != "on":
        return None
    return _NF4_KINDS[outputs > inputs]


def linear_kind(outputs, inputs):
    return "linear" if outputs <= inputs else "linear_wide"


def keep(kind, tensors, returned = True):
    """returned: the caller may write into the outputs before the side stream reads them, so a snapshot is copied."""
    state = _STATE
    if state.phase == "off" or _setting() == "off":
        return
    frame, replaying = _frame()
    if frame is None or replaying or not all(_DEVICE.usable(t) for t in tensors) or _DEVICE.capturing():
        return
    if state.fresh:
        state.forward_begins(tensors[0].device)
    kept = frame.outputs
    if kept is None:
        kept = frame.outputs = _Kept(state.newest, state.layers)
        state.layers += 1
        state.newest = weakref.ref(kept)
        # At most two layers' outputs wait on the card for their copy.
        while len(state.pending) >= 2:
            waiting = state.pending.popleft()()
            if waiting is not None:
                waiting.retire()
        state.pending.append(state.newest)
    calls = kept.entries.setdefault(kind, [])
    key = (tuple(tuple(t.shape) for t in tensors), tensors[0].dtype)
    if (kept.layer, kind, len(calls)) in state.unread:
        calls.append((key, None))
        return
    nbytes = sum(t.numel() * t.element_size() for t in tensors)
    state.used[kind] += nbytes
    if kind in _NF4_KINDS:   # as in _limits: the next batch may be a quarter longer
        state.used[kind, "locked"] += sum(_DEVICE.block_bytes(t.numel() * t.element_size() * 5 // 4) for t in tensors)
    kept.nbytes[kind] += nbytes
    state.layer[kind] = max(state.layer[kind], kept.nbytes[kind])
    saved = None
    if state.used[kind] <= state.limit.get(kind, 0):
        taken = []
        for t in tensors:
            block = _DEVICE.take(t)
            if block is None:
                break
            state.locking = state.locking or block[1] is None   # a new one: no copy to wait for
            taken.append(block)
        if len(taken) == len(tensors):
            saved = [_Saved(t.detach().clone() if returned else t.detach(), block) for t, block in zip(tensors, taken)]
            KEPT_OUTPUT_STATS["kept_" + kind] += 1
            KEPT_OUTPUT_STATS["bytes"] += nbytes
        else:
            for t, (block, event, epoch) in zip(tensors, taken):
                _DEVICE.give(t.device, block, event, epoch)
            taken = None
            state.limit[kind] = 0
            KEPT_OUTPUT_STATS["refused"] += 1
    calls.append((key, saved))


def take(kind, shapes, dtype):
    """In a replay, the first pass's outputs of this op call as `_Saved`s, or None to run the op."""
    if _STATE.phase == "off" and _STATE.steps == 0:
        return None
    frame, replaying = _frame()
    kept = frame.outputs if frame is not None and replaying else None
    if kept is None or _DEVICE.capturing():
        return None
    if not _STATE.fresh:
        # Backward has begun: the next first pass is a new forward.
        _STATE.fresh = True
        while _STATE.pending:
            waiting = _STATE.pending.popleft()()
            if waiting is not None:
                waiting.retire()
    if frame.pass_key is not kept.pass_key:
        kept.pass_key = frame.pass_key
        kept.cursor.clear()
    calls = kept.entries.get(kind)
    if not calls:
        return None
    if kept.cursor[kind] >= len(calls):
        kept.cursor[kind] = 0
    key, saved = calls[kept.cursor[kind]]
    if key != (tuple(tuple(s) for s in shapes), dtype):
        KEPT_OUTPUT_STATS["mismatch"] += 1
        calls.clear()   # not the call the first pass made: run the rest of this replay
        return None
    _STATE.unread.discard((kept.layer, kind, kept.cursor[kind]))
    kept.cursor[kind] += 1
    kept.asked[kind] = max(kept.asked[kind], kept.cursor[kind])
    kept.load()
    previous = kept.previous()
    if previous is not None:
        previous.load()
    if saved is not None:
        KEPT_OUTPUT_STATS["taken_" + kind] += 1
    return saved
