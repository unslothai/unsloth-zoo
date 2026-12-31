# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Layer-major gradient accumulation for block swap; an aborted window is rerun as a standard step."""

import functools
import os
from collections.abc import Mapping
import sys
import threading
import traceback
import weakref
from contextlib import ExitStack, contextmanager, nullcontext

import torch
import torch.utils.checkpoint
from unsloth_zoo.out_of_memory import is_out_of_memory, out_of_memory_errors

__all__ = [
    "LayerMajorAbort",
    "LayerMajorProvider",
    "layer_major_mode",
    "layer_major_stats",
    "rng_advance",
    "rng_consumption",
    "rng_load",
    "rng_same",
    "rng_snapshot",
    "boundary_bytes",
    "run_layer_major",
    "stall_fraction",
    "swap_totals",
    "compile_epoch",
    "COMPILED_IN_WINDOW",
]

_STATS = {"windows": 0, "micro_batches": 0, "layer_calls": 0, "recomputes": 0, "aborts": 0, "rng_mismatches": 0,
          "last_abort": None}
_TLS = threading.local()
_CACHE_KWARGS = ("past_key_value", "past_key_values", "cache", "layer_past")


class LayerMajorAbort(BaseException):
    """BaseException: trainer code catching Exception must not swallow it."""


def layer_major_mode():
    """'auto' runs windows only where block swap measured copy stalls."""
    v = os.environ.get("UNSLOTH_OFFLOAD_LAYER_MAJOR", "auto").strip().lower()
    if v in ("0", "false", "off", "no"):
        return "off"
    if v in ("1", "true", "on", "yes", "force"):
        return "on"
    return "auto"


def layer_major_stats(reset = False):
    out = dict(_STATS)
    if reset:
        for k in _STATS:
            _STATS[k] = None if k == "last_abort" else 0
    return out


def swap_totals(swapper):
    """Cumulative totals, read without resetting the swapper's stats() window; None when it keeps none."""
    try:
        swapper._harvest()
        out = dict(swapper._tot)
    except Exception:
        return None
    tier = getattr(swapper, "_disk_tier", None)
    if tier is not None:
        try:
            out.update({k: v for k, v in tier.stats().items() if k.startswith("disk_")})
        except Exception:
            pass
    return out


def stall_fraction(before, after):
    if before is None or after is None:
        return None
    d = {k: after.get(k, 0) - before.get(k, 0) for k in after}
    stall = max(d.get("stall_ms", 0), d.get("disk_wait_ms", 0))
    busy = d.get("compute_ms", 0) + stall
    return stall / busy if busy > 0 else None


def boundary_bytes(num_tokens, hidden_size, num_layers, element_size = 2):
    """Bytes held for every micro-batch's layer inputs, plus the last layer's output."""
    return sum(int(t) for t in num_tokens) * int(hidden_size) * (int(num_layers) + 1) * int(element_size)


class _ReplayAbort(Exception):
    """A decoder recompute does not match its forward: the window rolls back."""


_DISAGREE = "another rank stopped its layer-major window"


class _Agreement:
    """agree(ok, stage) is a MIN all-reduce, so every rank must cast every vote that is due."""
    def __init__(self, agree, backward = False):
        self.agree = agree
        self.stages = ("forward", "backward", "commit") if backward else ("forward", "commit")
        self.next = 0
        self.stage = 0 if agree is not None else 2   # 0: forward vote due, 1: a later vote due, 2: done

    def due(self, name):
        return self.stage != 2 and self.stages[self.next] == name

    def vote(self, ok):
        if self.stage == 2:
            return ok and self.agree is None
        stage = self.stages[self.next]
        result = bool(self.agree(bool(ok), stage))
        self.next += 1
        self.stage = 2 if (self.next == len(self.stages) or not result) else 1
        return result

    def close(self):
        """A window that stops early: False for every vote still due."""
        while self.stage != 2:
            self.vote(False)


class LayerMajorProvider:
    """Optional weight-residency hooks; rollback() must put the layout back as begin() found it."""
    vote_before_backward = False
    strict_backward = False

    def begin(self):
        pass

    def forward_end(self, l):
        pass

    def backward_start(self):
        pass

    def backward_end(self, l):
        pass

    def input_backward_end(self, m):
        pass

    def finish(self):
        pass

    def rollback(self):
        pass

    def drain(self):
        pass

    def owns_hook(self, hook):
        return False


def _provider_call(provider, name, *args):
    if provider is None:
        return None
    fn = getattr(provider, name, None)
    return fn(*args) if fn is not None else None


def _saved_tensor_hooks_active():
    """Without the torch query, entering disable_saved_tensors_hooks raises while hooks are registered."""
    try:
        return torch._C._autograd._top_saved_tensors_default_hooks(False) is not None
    except (AttributeError, TypeError):
        pass
    try:
        with torch.autograd.graph.disable_saved_tensors_hooks("unsloth layer-major probe"):
            return False
    except RuntimeError:
        return True


def _is_cache(obj):
    if obj is None or isinstance(obj, (torch.Tensor, bool, int, float, str, tuple, list, dict)):
        return False
    cache_utils = sys.modules.get("transformers.cache_utils")
    base = getattr(cache_utils, "Cache", None)
    if isinstance(base, type) and isinstance(obj, base):
        return True
    return "Cache" in type(obj).__name__ or "cache" in type(obj).__name__


_RECORD_SKIP = ("hidden_states", "_hidden_states_layers")


def _capture_collector():
    """transformers 5.x: this thread's active output collector (key -> list), or None."""
    mod = sys.modules.get("transformers.utils.output_capturing")
    var = getattr(mod, "_active_collector", None)
    try:
        active = var.get() if var is not None else None
    except Exception:
        return None
    return active if isinstance(active, dict) else None


def _is_capture_hook(hook):
    """Hooks that record only while a collector is active, or only their own thread's calls."""
    if getattr(hook, "_unsloth_router_recorder", None) is not None:
        return True
    return getattr(hook, "__module__", None) == "transformers.utils.output_capturing" and \
        getattr(hook, "__name__", None) == "output_capturing_hook"


def _code_mentions(code, name, depth = 0):
    if name in code.co_names or name in code.co_varnames or name in code.co_freevars or name in code.co_cellvars:
        return True
    return depth < 4 and any(_code_mentions(c, name, depth + 1) for c in code.co_consts if hasattr(c, "co_names"))


def _forward_swapping_capture():
    """transformers 4.x check_model_inputs assigns a capture wrapper to `module.forward` per model call."""
    gen = sys.modules.get("transformers.utils.generic")
    fn = getattr(gen, "check_model_inputs", None)
    code = getattr(fn, "__code__", None)
    return code is not None and "transformers.utils.output_capturing" not in sys.modules and \
        _code_mentions(code, "monkey_patched_layers")


def _closure(fn):
    code, cells = getattr(fn, "__code__", None), getattr(fn, "__closure__", None)
    if code is None or not cells:
        return {}
    out = {}
    for name, cell in zip(code.co_freevars, cells):
        try:
            out[name] = cell.cell_contents
        except ValueError:
            pass
    return out


def _recording_on(model, key):
    config = getattr(model, "config", None)
    configs = [config]
    get = getattr(config, "get_text_config", None)
    if callable(get):
        try:
            configs.append(get())
        except Exception:
            pass
    return any(bool(getattr(c, f"output_{key}", False)) for c in configs if c is not None)


def _recorder_targets(model, layers):
    """Keys a caller asks for per call are unknown here; a forward swapped for them aborts the window."""
    specs = []
    for module in ([model] if model is not None else []) + list(layers):
        for m in module.modules():
            flags = getattr(type(m), "_can_record_outputs", None)
            if isinstance(flags, dict):
                for key, value in flags.items():
                    if _recording_on(model, key):
                        specs.extend(value if isinstance(value, list) else [value])
    classes = set()
    if not specs:
        return classes
    for layer in layers:
        for m in layer.modules():
            for spec in specs:
                target = spec if isinstance(spec, type) else getattr(spec, "target_class", None)
                name = spec if isinstance(spec, str) else getattr(spec, "class_name", None)
                if (isinstance(target, type) and isinstance(m, target)) or \
                        (isinstance(name, str) and type(m).__name__.endswith(name)):
                    classes.add(type(m))
    return classes


def _capture_wrapper_vars(fn):
    cv = _closure(fn)
    sink = cv.get("collected_outputs")
    if isinstance(sink, dict) and "key" in cv and "index" in cv and "orig_forward" in cv:
        return cv
    return None


# The trainer checks this flag: windows carry router losses.
MOE_ROUTER_LOSSES = True
_MIRROR_KEYS = ("_unsloth_eager_value", "_unsloth_eager_single", "_unsloth_eager_unordered")
_MIRROR = [None]   # (collector variable, its mirror state when the window started); one window per process


def _collector_var():
    """transformers 5.x's output collector, when Unsloth mirrors it for compiled code (temporary_patches/misc.py)."""
    var = getattr(sys.modules.get("transformers.utils.output_capturing"), "_active_collector", None)
    return var if var is not None and getattr(type(var), "_unsloth_eager_mirror", False) else None


@contextmanager
def _collector_mirror_scope():
    """Without the restore, the mirror would read as multi-threaded and compiled code would take another path."""
    var = _collector_var()
    if var is None:
        _MIRROR[0] = None
    else:
        # The active-set list is saved by its contents; the thread-local depth object is left out.
        keys = set(_MIRROR_KEYS) | {k for k in var.__dict__ if k.startswith("_unsloth_eager") and k != "_unsloth_eager_tls"}
        saved = {k: var.__dict__.get(k, _MISSING) for k in keys}
        if isinstance(saved.get("_unsloth_eager_active"), list):
            saved["_unsloth_eager_active"] = (saved["_unsloth_eager_active"], list(saved["_unsloth_eager_active"]))
        _MIRROR[0] = (var, saved)
    if var is not None:
        # The mirror follows the current micro-batch, single-threaded, as in standard training.
        cls = type(var)

        def _set(value, _cls = cls, _var = var):
            token = _cls.set(_var, value)
            _mirror_pin()
            return token

        def _reset(token, _cls = cls, _var = var):
            result = _cls.reset(_var, token)
            _mirror_pin()
            return result
        var.__dict__["set"], var.__dict__["reset"] = _set, _reset
    try:
        yield
    finally:
        if var is not None:
            var.__dict__.pop("set", None)
            var.__dict__.pop("reset", None)
        _mirror_settle()
        _MIRROR[0] = None


@contextmanager
def _collector_replayed():
    """A compiled layer's recompute reads the collector its forward saw, as in standard training's backward: without it
    layers with output recorders (Gemma 4) miss every graph standard steps built. The window recomputes outside autograd."""
    flag = getattr(sys.modules.get("unsloth_zoo.temporary_patches.misc"), "_WINDOW_RECOMPUTE", None)
    if flag is None:
        yield
        return
    flag[0] += 1
    try:
        yield
    finally:
        flag[0] -= 1


def _mirror_pin():
    """Compiled code must read this micro-batch's collector as if it were the only active one."""
    if _MIRROR[0] is None:
        return
    var = _MIRROR[0][0]
    try:
        active = var.context_var.get()
    except Exception:
        return
    var.__dict__["_unsloth_eager_value"] = active
    var.__dict__["_unsloth_eager_single"] = True


def _mirror_settle():
    if _MIRROR[0] is None:
        return
    var, saved = _MIRROR[0]
    for k, v in saved.items():
        if v is _MISSING:
            var.__dict__.pop(k, None)
        elif k == "_unsloth_eager_active" and isinstance(v, tuple):
            v[0][:] = v[1]
            var.__dict__[k] = v[0]
        else:
            var.__dict__[k] = v


_MODULE_INTERNALS = frozenset(vars(torch.nn.Module())) | {"forward"}
_CALL_STATE = [None]   # the running window's _CallState (one window per process)


def _tensor_bearing(value, depth = 0):
    if isinstance(value, torch.Tensor):
        return True
    if depth < 2 and isinstance(value, (tuple, list)):
        return any(_tensor_bearing(v, depth + 1) for v in value)
    if depth < 2 and isinstance(value, dict):
        return any(_tensor_bearing(v, depth + 1) for v in value.values())
    return False


try:
    from torch._C._dynamo.guards import dict_version as _dict_version
except ImportError:
    _dict_version = None


_OWN_WRITES = weakref.WeakSet()   # first layers of decoders whose layers wrote per-call state only into themselves


class _CallState:
    """Tensor-bearing attributes set per model call are swapped per micro-batch; plain counters stay shared."""
    def __init__(self, layers):
        seen, self.modules, self.owned = {}, [], []
        for layer in layers:
            own = []
            for mod in layer.modules():
                i = seen.setdefault(id(mod), len(self.modules))
                if i == len(self.modules):
                    self.modules.append(mod)
                own.append(i)
            self.owned.append(own)
        # A decoder's first window looks at every module at every change of turn: with thousands of expert modules per
        # layer that took seconds. If no layer wrote into another one, later windows look at the layers that just ran.
        self.first, self.strays = (layers[0] if len(layers) else None), False
        self.local = self.first is not None and self.first in _OWN_WRITES
        self.start = [{k: v for k, v in mod.__dict__.items() if k not in _MODULE_INTERNALS} for mod in self.modules]
        self.views, self.keys = {}, set()
        # Never refresh a version: a newly assigned empty list can gain tensors later without a dict write.
        self.versions, self.written = None, set()
        if _dict_version is not None and os.environ.get("UNSLOTH_LAYER_MAJOR_DICT_GUARD", "1") != "0":
            self.versions = list(map(_dict_version, map(vars, self.modules)))

    def _written(self, l):
        """Modules written to since the window began, after decoder layer `l` ran (None: after the whole call)."""
        if self.versions is None:
            return range(len(self.modules))
        near = () if l is None else [i for own in self.owned[max(l - 1, 0):l + 1] for i in own]
        if self.local and l is not None:
            self.written.update(i for i in near if _dict_version(self.modules[i].__dict__) != self.versions[i])
        else:
            now = list(map(_dict_version, map(vars, self.modules)))
            for i in self.written:
                now[i] = self.versions[i]
            if now != self.versions:
                new = {i for i, (a, b) in enumerate(zip(now, self.versions)) if a != b}
                self.strays = self.strays or not new.issubset(near)
                self.written |= new
        return sorted(self.written)

    def settled(self):
        """After a call: a reason to abandon the window if a layer wrote into another one unseen."""
        if self.strays and self.first is not None:
            _OWN_WRITES.discard(self.first)
        return "a decoder layer wrote per-call state into another decoder layer" if self.strays and self.local else None

    def _value(self, m, k):
        view = self.views.get(m)
        if view is not None and k in view:
            return view[k]
        return self.start[k[0]].get(k[1], _MISSING)

    def record(self, m, l = None):
        """Call while micro-batch m's view is still live, after its call of decoder layer `l` (None: after its last one)."""
        for i in self._written(l):
            for key, value in self.modules[i].__dict__.items():
                if key in _MODULE_INTERNALS:
                    continue
                k = (i, key)
                expect = self._value(m, k)
                if value is not expect and (k in self.keys or _tensor_bearing(value) or _tensor_bearing(expect)):
                    self.keys.add(k)
                    self.views.setdefault(m, {})[k] = value
        for i, key in [k for k in self.keys if k[1] not in self.modules[k[0]].__dict__]:
            if self._value(m, (i, key)) is not _MISSING:
                self.views.setdefault(m, {})[(i, key)] = _MISSING

    def load(self, m):
        for i, key in self.keys:
            value = self.start[i].get(key, _MISSING) if m is None else self._value(m, (i, key))
            d = self.modules[i].__dict__
            if value is _MISSING:
                d.pop(key, None)
            else:
                d[key] = value


def _unwrapped_forward(mod):
    """None when there is no instance forward, or it is the class forward check_model_inputs assigns back."""
    fn = mod.__dict__.get("forward")
    for _ in range(8):
        cv = _capture_wrapper_vars(fn) if fn is not None else None
        if cv is None:
            break
        fn = cv["orig_forward"]
    if getattr(fn, "__self__", None) is mod and getattr(fn, "__func__", None) is getattr(type(mod), "forward", None):
        return None
    return fn


_NO_COMPILE_MESSAGE = "torch.compile stance is 'fail_on_recompile'"


def compile_refused(error):
    """A window refused a new graph and its standard retry compiles it: callers re-raise, never latch a fallback."""
    return isinstance(error, RuntimeError) and _NO_COMPILE_MESSAGE in str(error)


def _recompile_limit(error):
    """True for a compile the window must not do: it rolls back and the caller's standard step compiles."""
    if compile_refused(error):
        return True
    exc = sys.modules.get("torch._dynamo.exc")
    kinds = tuple(cls for name in ("FailOnRecompileLimitHit", "RecompileLimitExceeded", "CacheLimitExceeded")
                  if isinstance(cls := getattr(exc, name, None), type))
    return bool(kinds) and isinstance(error, kinds)


def _first_line(error):
    """Function name only: no source paths, guard values or tensor data in the trainer's log."""
    import re
    found = re.search(r"function name: '([A-Za-z_][A-Za-z0-9_.<>]*)'", str(error))
    return f"cache miss in {found.group(1)}" if found else "cache miss"


def _no_compiles():
    """Graphs compiled in the window's call order would stay cached and change later standard steps' kernels."""
    compiler = getattr(torch, "compiler", None)
    set_stance = getattr(compiler, "set_stance", None)
    if set_stance is None or "torch._dynamo" not in sys.modules:
        return nullcontext()
    # A stance the caller set stays: under force_eager a warm compiled graph must not run in the window.
    active = getattr(getattr(sys.modules.get("torch._dynamo.eval_frame"), "_stance", None), "stance", "default")
    if active != "default":
        return nullcontext()
    try:
        return set_stance("fail_on_recompile")
    except Exception:
        return nullcontext()


def _compiles_unguarded():
    """torch < 2.6 has no set_stance: once anything was compiled, a window could compile in its own order."""
    if getattr(getattr(torch, "compiler", None), "set_stance", None) is not None:
        return False
    epoch = compile_epoch()
    return epoch is not None and any(v for _, v in epoch)


def _all_rng_state():
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
    return torch.get_rng_state(), cuda


def _set_all_rng_state(state):
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


# Each micro-batch has its own generator cursor, starting where standard accumulation would start it.

_MT_N, _MT_M = 624, 397
# seed u64, left i32, seeded i32, next u64, 624 x u64 MT19937 words, then cached normal samples
_CPU_STATE_BYTES = 5056
_CPU_WORDS = 24
_CPU_TAIL = _CPU_WORDS + 8 * _MT_N
# Most MT19937 twists rng_consumption walks before calling CPU consumption uncountable.
_MT_MAX_TWISTS = 1 << 18


def _mt_twist(words):
    """MT19937 regeneration (ATen's mt19937::next_state) of 624 uint32 words."""
    import numpy as np
    old = words
    new = np.empty_like(old)
    upper, lower, matrix = np.uint32(0x80000000), np.uint32(0x7fffffff), np.uint32(0x9908b0df)

    def mix(u, v):
        return (((u & upper) | (v & lower)) >> np.uint32(1)) ^ np.where(v & np.uint32(1), matrix, np.uint32(0))

    k = _MT_N - _MT_M
    new[:k] = old[_MT_M:] ^ mix(old[:k], old[1:k + 1])
    new[k:2 * k] = new[:k] ^ mix(old[k:2 * k], old[k + 1:2 * k + 1])
    new[2 * k:_MT_N - 1] = new[k:_MT_N - 1 - k] ^ mix(old[2 * k:_MT_N - 1], old[2 * k + 1:_MT_N])
    new[_MT_N - 1] = new[_MT_M - 1] ^ mix(old[_MT_N - 1:], new[:1])[0]
    return new


def _cpu_parse(state):
    """Returns ((seed, seeded), normalised next, words, tail) of a CPU generator state."""
    import numpy as np
    import struct
    if len(state) != _CPU_STATE_BYTES:
        return None
    seed, left, seeded, nxt = struct.unpack_from("<QiiQ", state, 0)
    if left + nxt != _MT_N + 1:
        if not (left == 1 and nxt == 0):
            return None
        nxt = _MT_N   # freshly seeded: the next draw regenerates, exactly as after 624 draws
    words = np.frombuffer(state, dtype = "<u8", count = _MT_N, offset = _CPU_WORDS).astype(np.uint32)
    return (seed, seeded), nxt, words, bytes(state[_CPU_TAIL:])


def _cpu_build(head, nxt, words, tail):
    import struct
    seed, seeded = head
    return (struct.pack("<QiiQ", seed, _MT_N + 1 - nxt, seeded, nxt) + words.astype("<u8").tobytes() + tail)


def _cpu_same(a, b):
    if a == b:
        return True
    pa, pb = _cpu_parse(a), _cpu_parse(b)
    if pa is None or pb is None:
        return False
    return pa[0] == pb[0] and pa[1] == pb[1] and pa[3] == pb[3] and bool((pa[2] == pb[2]).all())


def _rng_devices():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return list(range(torch.cuda.device_count()))
    return []


def rng_snapshot(devices = None):
    devices = _rng_devices() if devices is None else [torch.device(d).index if not isinstance(d, int) else d
                                                       for d in devices]
    cuda = tuple((d, bytes(torch.cuda.default_generators[d].get_state().numpy().tobytes())) for d in devices)
    return bytes(torch.get_rng_state().numpy().tobytes()), cuda


def rng_load(snapshot):
    cpu, cuda = snapshot
    torch.set_rng_state(torch.frombuffer(bytearray(cpu), dtype = torch.uint8))
    for d, state in cuda:
        torch.cuda.default_generators[d].set_state(torch.frombuffer(bytearray(state), dtype = torch.uint8))


def _cuda_split(state):
    import struct
    seed, offset = struct.unpack_from("<QQ", state, 0)
    return seed, offset


def rng_same(a, b):
    """Whether two snapshots hold the same positions; a freshly seeded CPU state equals one 624 draws on."""
    if not _cpu_same(a[0], b[0]):
        return False
    # A device only one snapshot has makes them differ.
    return dict(a[1]) == dict(b[1])


def rng_consumption(before, after):
    """(CPU 32-bit draws, ((device, Philox offset delta), ...)), or None when a count cannot replay it."""
    if before[0] == after[0]:
        count = 0
    else:
        pa, pb = _cpu_parse(before[0]), _cpu_parse(after[0])
        if pa is None or pb is None or pa[0] != pb[0] or pa[3] != pb[3]:
            return None
        words, twists = pa[2], 0
        while not (words == pb[2]).all():
            twists += 1
            if twists > _MT_MAX_TWISTS:
                return None
            words = _mt_twist(words)
        count = twists * _MT_N + pb[1] - pa[1]
        if count < 0:
            return None
    deltas, other = [], dict(after[1])
    if set(other) != {d for d, _ in before[1]}:
        return None   # a CUDA generator only one snapshot has (initialised in between): no countable delta
    for d, state in before[1]:
        (s0, o0), (s1, o1) = _cuda_split(state), _cuda_split(other[d])
        if s0 != s1 or o1 < o0 or len(state) != len(other[d]):
            return None
        if o1 != o0:
            deltas.append((d, o1 - o0))
    return count, tuple(deltas)


ZERO_CONSUMPTION = (0, ())


def rng_advance(snapshot, consumption):
    import struct
    cpu, cuda = snapshot
    count, deltas = consumption
    if count:
        p = _cpu_parse(cpu)
        if p is None:
            raise ValueError("unrecognised CPU generator state")
        head, nxt, words, tail = p
        total = nxt + int(count)
        twists = (total - 1) // _MT_N
        for _ in range(twists):
            words = _mt_twist(words)
        cpu = _cpu_build(head, total - twists * _MT_N, words, tail)
    if deltas:
        delta = dict(deltas)
        out = []
        for d, state in cuda:
            if delta.get(d):
                seed, offset = _cuda_split(state)
                state = struct.pack("<QQ", seed, offset + int(delta[d])) + state[16:]
            out.append((d, state))
        cuda = tuple(out)
    return cpu, cuda


# Compiling in window order can pick other graphs and kernels than a standard step would.
COMPILED_IN_WINDOW = "torch.compile built new graphs inside the window"


def compile_epoch():
    """Changes whenever Dynamo, AOTAutograd or Inductor compiles; None when torch._dynamo was never imported."""
    utils = sys.modules.get("torch._dynamo.utils")
    counters = getattr(utils, "counters", None)
    if counters is None:
        return None
    try:
        inductor = counters.get("inductor", {})
        # Graphs, not frames: Dynamo also counts frames it looks at and leaves alone.
        return (("graphs", counters.get("stats", {}).get("unique_graphs", 0)),
                ("aot_autograd", sum(counters.get("aot_autograd", {}).values())),
                ("inductor_graphs", sum(v for k, v in inductor.items() if str(k).startswith("fxgraph_cache"))))
    except Exception:
        return (("unknown", 0),)


def _epoch_change(before, after):
    if before is None or after is None:
        return "torch._dynamo imported"
    b = dict(before)
    return ", ".join(f"{k} +{v - b.get(k, 0)}" for k, v in after if v != b.get(k, 0))


def _autocast_state():
    state = []
    devices = ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",)
    for dev in devices:
        try:
            state.append((dev, torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev)))
        except (TypeError, RuntimeError, AttributeError):
            pass
    return tuple(state), torch.is_autocast_cache_enabled()


def _autocast(state):
    devices, cache = state
    stack = ExitStack()
    for dev, enabled, dtype in devices:
        stack.enter_context(torch.autocast(device_type = dev, enabled = enabled, dtype = dtype,
                                           cache_enabled = cache))
    return stack


def _rng_state(devices):
    """CPU generator state and those of the CUDA devices a layer call runs on (its parameters' and its input's):
    the recompute must draw the same dropout masks."""
    return torch.get_rng_state(), [(d, torch.cuda.get_rng_state(d)) for d in devices]


@contextmanager
def _replay_rng(state):
    cpu, devices = state
    with torch.random.fork_rng(devices = [d for d, _ in devices], enabled = True):
        torch.set_rng_state(cpu)
        for d, dev_state in devices:
            torch.cuda.set_rng_state(dev_state, d)
        yield


def _unread_forward(layer, orig_call):
    cls = getattr(sys.modules.get("transformers.modeling_layers"), "GradientCheckpointingLayer", None)
    if orig_call is not torch.nn.Module.__call__ and (cls is None or orig_call is not cls.__call__):
        return None
    forward = layer.forward
    fn = getattr(forward, "__func__", None)
    if (
        getattr(forward, "__self__", None) is not layer
        or fn is not type(layer).forward
        or not getattr(fn, "_unsloth_mlp_output_unread", False)
        or (getattr(fn, "_unsloth_gated", False) and not getattr(layer, "_unsloth_fast_path", False))
        or getattr(layer._call_impl, "__func__", None) is not torch.nn.Module._call_impl
        or getattr(layer, "_compiled_call_impl", None) is not None
    ):
        return None
    # functools.wraps copies the flag onto output observers too, so only known shims may be unwrapped.
    for _ in range(4):
        if not hasattr(fn, "__wrapped__"):
            return forward if getattr(fn, "_unsloth_mlp_output_unread", False) else None
        if getattr(fn, "__globals__", {}).get("__name__") not in (
            "transformers.modeling_layers", "unsloth.models._block_compile", "unsloth.models.llama",
        ):
            return None
        fn = fn.__wrapped__
    return None


def _recompute_marker(layer, orig_call, unread):
    """Without this marker the window's recompute misses every compiled graph standard steps built."""
    gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    marker = getattr(gc, "_gradient_checkpoint_recompute_marker", None)
    if marker is None:
        return nullcontext()
    return marker(_unread_forward(layer, orig_call) if unread else None)


@contextmanager
def _checkpointing_off(layer):
    """The window is the checkpoint: the layer's own checkpoint wrapper must pass the call through."""
    value = getattr(layer, "gradient_checkpointing", False)
    if not value:
        yield
        return
    # The flag can be a class property without a deleter: restore the instance keys the assignment wrote.
    state = layer.__dict__
    before = dict(state)
    layer.gradient_checkpointing = False
    written = {k: (k in before, before.get(k)) for k, v in state.items() if k not in before or before[k] is not v}
    try:
        yield
    finally:
        if written:
            for k, (had, old) in written.items():
                if had:
                    state[k] = old
                else:
                    state.pop(k, None)
        else:
            # The setter keeps the value outside the instance dict: assign the old value back through it.
            layer.gradient_checkpointing = value


def _uncached(layer, kwargs):
    """Clears the cache as transformers' checkpointing does: the backward replay would update it twice."""
    if not (getattr(layer, "gradient_checkpointing", False) and layer.training):
        return kwargs
    if kwargs.get("use_cache"):
        kwargs["use_cache"] = False
    if not getattr(layer, "_can_checkpoint_with_cache", False):
        for k in _CACHE_KWARGS:
            if kwargs.get(k) is not None:
                kwargs[k] = None
    return kwargs


def _hidden(args, kwargs):
    if args and isinstance(args[0], torch.Tensor):
        return args[0], 0
    h = kwargs.get("hidden_states")
    if isinstance(h, torch.Tensor):
        return h, "hidden_states"
    return None, None


def _with_hidden(args, kwargs, where, x):
    if where == 0:
        return (x,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs[where] = x
    return tuple(args), kwargs


def _needs_grad(obj, depth = 0, skip = ()):
    if isinstance(obj, torch.Tensor):
        return obj.requires_grad and id(obj) not in skip
    if depth < 3 and isinstance(obj, (tuple, list)):
        return any(_needs_grad(o, depth + 1, skip) for o in obj)
    if depth < 3 and isinstance(obj, Mapping):
        return any(_needs_grad(o, depth + 1, skip) for o in obj.values())
    return False


def _shared_state(obj, depth = 0, empties = None):
    """Mutable state a later layer may read: the no-grad forward would hand it detached tensors."""
    if isinstance(obj, (Mapping, list)):
        if len(obj) or empties is None:
            return True
        empties.append(obj)
        return False
    if depth < 3 and isinstance(obj, tuple):
        return any(_shared_state(o, depth + 1, empties) for o in obj)
    return False


class _RecordingDict(dict):
    """A copy of a layer's mapping argument that records reads of keys an earlier decoder layer wrote."""
    def __init__(self, items, written, bad):
        super().__init__(items)
        self._written, self._bad = written, bad

    def _read(self, key):
        if key in self._written:
            self._bad.append(key)

    def __getitem__(self, key):
        self._read(key)
        return super().__getitem__(key)

    def get(self, key, default = None):
        self._read(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._read(key)
        return super().__contains__(key)

    def _read_all(self):
        if self._written:
            self._bad.extend(self._written)

    def __iter__(self):
        self._read_all()
        return super().__iter__()

    def keys(self):
        self._read_all()
        return super().keys()

    def values(self):
        self._read_all()
        return super().values()

    def items(self):
        self._read_all()
        return super().items()

    def setdefault(self, key, default = None):
        self._read(key)
        return super().setdefault(key, default)

    def pop(self, key, *default):
        self._read(key)
        return super().pop(key, *default)

    def popitem(self):
        self._read_all()
        return super().popitem()

    def copy(self):
        self._read_all()
        return dict(super().items())

    def __or__(self, other):
        self._read_all()
        return dict(super().items()) | other

    def __reduce__(self):
        self._read_all()
        return dict, (dict(super().items()),)


class _SharedMappings:
    """Layers get recording copies: reading a key another layer wrote would see no-grad tensors, so it aborts."""
    def __init__(self):
        self.written = {}     # id(real mapping) -> keys written during the window
        self.originals = {}   # id(real mapping) -> (mapping, its contents before the window's first write)
        self.published = []   # leaves standing for values written under grad mode
        self.published_ids = set()

    @staticmethod
    def accepted(obj):
        from collections import UserDict
        return type(obj) is dict or isinstance(obj, UserDict)

    def wrap(self, obj, bad):
        """(proxy to pass, real store, the proxy's store, keys written so far)"""
        from collections import UserDict
        written = self.written.setdefault(id(obj), set())
        if isinstance(obj, UserDict):
            proxy = type(obj).__new__(type(obj))
            proxy.__dict__.update(obj.__dict__)
            proxy.data = _RecordingDict(obj.data, written, bad)
            return proxy, obj.data, proxy.data, written
        proxy = _RecordingDict(obj, written, bad)
        return proxy, obj, proxy, written

    def commit(self, real, copy, written):
        """False when the call deleted a key; a gradient on a published leaf rolls back the window."""
        if any(not dict.__contains__(copy, k) for k in list(dict.keys(real))):
            return False
        for k in list(dict.keys(copy)):
            v = dict.__getitem__(copy, k)
            if k not in real or real[k] is not v:
                if id(real) not in self.originals:
                    self.originals[id(real)] = (real, dict(dict.items(real)))
                real[k] = self._publish(v)
                written.add(k)
        return True

    def _publish(self, value, depth = 0):
        if isinstance(value, torch.Tensor):
            if not value.requires_grad:
                return value
            leaf = value.detach().requires_grad_(True)
            self.published.append(leaf)
            self.published_ids.add(id(leaf))
            return leaf
        if depth < 3 and type(value) in (tuple, list):
            return type(value)(self._publish(v, depth + 1) for v in value)
        return value

    def used_published(self):
        return any(leaf.grad is not None for leaf in self.published)

    def restore(self):
        for real, before in self.originals.values():
            dict.clear(real)
            dict.update(real, before)
        self.originals.clear()


def _grad_observable(obj, allowed, limit = 4096, skip = ()):
    """Whether a gradient into `obj` may reach a leaf not in `allowed` (ids); too large a graph counts as yes."""
    pending, nodes, seen = [obj], [], {}
    while pending:
        o = pending.pop()
        if isinstance(o, torch.Tensor):
            if o.requires_grad and id(o) not in skip:
                if o.grad_fn is None:
                    if id(o) not in allowed:
                        return True
                else:
                    nodes.append(o.grad_fn)
        elif isinstance(o, (tuple, list)):
            pending.extend(o)
        elif isinstance(o, Mapping):
            pending.extend(o.values())
    while nodes:
        node = nodes.pop()
        if node is None or id(node) in seen:
            continue
        seen[id(node)] = node   # holds the wrapper: a freed one's id could be reused by an unvisited node
        if len(seen) > limit:
            return True
        variable = getattr(node, "variable", None)
        if isinstance(variable, torch.Tensor) and id(variable) not in allowed:
            return True
        nodes.extend(fn for fn, _ in getattr(node, "next_functions", ()))
    return False


def _detach_tensors(obj, depth = 0, skip = ()):
    if isinstance(obj, torch.Tensor):
        return obj.detach() if obj.requires_grad and id(obj) not in skip else obj
    if depth < 3 and type(obj) in (tuple, list):
        return type(obj)(_detach_tensors(o, depth + 1, skip) for o in obj)
    return obj


def _state_object(obj):
    """A per-call state object (DeepSeek-V4.1's group state), not a mapping, list or cache."""
    if isinstance(obj, (torch.Tensor, Mapping, tuple, list, str, bytes)) or obj is None or _is_cache(obj):
        return False
    return all(callable(getattr(obj, name, None)) for name in ("items", "update", "clear", "copy"))


def _tensors(*objs):
    pending = [(o, 0) for o in objs]
    while pending:
        o, depth = pending.pop()
        if isinstance(o, torch.Tensor):
            yield o
        elif depth < 4 and isinstance(o, (tuple, list)):
            pending.extend((v, depth + 1) for v in o)
        elif depth < 4 and isinstance(o, Mapping):
            pending.extend((v, depth + 1) for v in o.values())


def _set_state(obj, items):
    obj.clear()
    obj.update(items)


def _contains_cache(values):
    pending, seen = list(values), set()
    while pending:
        value = pending.pop()
        if _is_cache(value):
            return True
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
    return False


def _output_metadata(out):
    """Container type and the values after the hidden states; floats as bytes, so -0.0 and NaN compare exactly."""
    import struct

    values = tuple(out[1:]) if type(out) in (tuple, list) else ()
    return type(out), tuple((torch.Tensor, tuple(v.shape), v.dtype, v.device) if isinstance(v, torch.Tensor) else
                            (type(v), struct.pack("!d", v) if type(v) is float else v) for v in values)


def _stock_checkpoint(fn):
    """Checked by provenance: an integration can rebind torch.utils.checkpoint.checkpoint to a wrapper."""
    ck = torch.utils.checkpoint
    body = getattr(fn, "__wrapped__", fn)
    code = getattr(body, "__code__", None)
    if code is None or getattr(body, "__globals__", None) is not vars(ck) or code.co_name != "checkpoint":
        return False
    if fn is body:
        return True
    outer = getattr(fn, "__globals__", {}) or {}
    return outer.get("__name__") == "torch._compile" and getattr(fn, "__wrapped__", None) is body


def _unsloth_non_reentrant(fn):
    """Matches the wrapper in unsloth/models/non_reentrant_checkpoint.py, which forces use_reentrant False."""
    return getattr(fn, "__module__", None) == "unsloth.models.non_reentrant_checkpoint" and \
        getattr(fn, "__qualname__", None) == "non_reentrant_checkpoint.<locals>._nonre_checkpoint" and \
        _stock_checkpoint(getattr(fn, "_unsloth_original", None))


def _compiled_layers(layers):
    optimized = getattr(getattr(torch, "_dynamo", None), "OptimizedModule", None)
    for layer in layers:
        forward = getattr(type(layer), "forward", None)
        # By the code's file: the block compile wrapper copies the original forward's __module__ (functools.wraps).
        code = getattr(forward, "__code__", None)
        if (getattr(forward, "__module__", "") or "").startswith("unsloth.models._block_compile") or \
                os.path.basename(getattr(code, "co_filename", "") or "") == "_block_compile.py":
            return True
        for m in layer.modules():
            if getattr(m, "_compiled_call_impl", None) is not None or (optimized is not None and isinstance(m, optimized)):
                return True
    return False


def _kv_shared_layers(layers):
    for layer in layers:
        for module in layer.modules():
            if getattr(module, "is_kv_shared_layer", False) is True:
                return True
    return False


_CKPT_SHIMS = ("unsloth_checkpoint", "unsloth_gradient_checkpoint", "unsloth_offloaded_gradient_checkpoint")


def _unsloth_checkpoint_function():
    """Whether Unsloth's patch is in: torch's reentrant checkpoint then runs UnslothCheckpointFunction too."""
    return getattr(torch.utils.checkpoint.CheckpointFunction, "__name__", "") == "UnslothCheckpointFunction"


@contextmanager
def _unsloth_frames(layer, x, swapper = None, calls = None, last = False):
    """Yields [refusal reason, routing frame, (scope, saved-attention frame), whether a shim, store dtype]."""
    state = [None, None, None, False, None]
    gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    fn = getattr(layer, "_gradient_checkpointing_func", None)
    for _ in range(4):
        attrs = getattr(fn, "__dict__", None) or {}
        if isinstance(fn, functools.partial):
            fn = fn.func
        elif swapper is not None and attrs.get("_unsloth_block_swap") is swapper and \
                attrs.get("_unsloth_block_swap_wrapper") is fn:
            fn = fn.__wrapped__
        else:
            break
    shim = gc is not None and any(fn is getattr(gc, name, None) for name in _CKPT_SHIMS)
    state[3] = shim
    if gc is None or not (shim or _unsloth_checkpoint_function()):
        yield state
        return
    store = getattr(gc, "_offload_store_dtype", None)
    # Every path but unsloth_gradient_checkpoint (which keeps the input as is) runs UnslothCheckpointFunction.
    exact = shim and fn is getattr(gc, "unsloth_gradient_checkpoint", None)
    refused = "Unsloth's checkpoint stores float32 layer inputs in bfloat16 for the recompute"
    if not exact and calls is not None and x.requires_grad:
        # Unsloth numbers only calls whose input needs grad, and keeps the last of them exact.
        calls["n"] += 1
        rounding = getattr(gc, "_offload_rounding", None)
        if rounding is None:
            state[0] = refused
        else:
            state[4], problem = rounding(x, calls["n"])
            if problem is None and store is not None and store(x) != x.dtype:
                if (calls["n"] == getattr(gc, "LAST_GC_INDEX", None)) != bool(last):
                    problem = "Unsloth's checkpoint numbers the decoder layers differently from the window"
            if problem is None and last and calls["rounded"] and calls["n"] != getattr(gc, "LAST_GC_INDEX", None):
                problem = "Unsloth's checkpoint numbers the decoder layers differently from the window"
            if problem is not None:
                state[0] = f"{refused} ({problem})"
            calls["rounded"] = calls["rounded"] or state[4] is not None
        if state[0] is not None:
            yield state
            return
    elif not exact and store is not None and store(x) != x.dtype:
        state[0] = refused
        yield state
        return
    with ExitStack() as stack:
        scope, new_frame = getattr(gc, "_checkpoint_routing_scope", None), getattr(gc, "_new_checkpoint_routing_frame", None)
        frame = new_frame((x,)) if scope is not None and new_frame is not None else None
        if frame is not None:
            state[1] = frame
            stack.enter_context(scope(frame, False))
        saved = sys.modules.get("unsloth_zoo.saved_attention")
        new_attention = getattr(saved, "new_saved_attention_frame", None)
        attention_scope = getattr(saved, "saved_attention_scope", None)
        if not exact and new_attention is not None and attention_scope is not None:
            # UnslothCheckpointFunction may keep attention outputs for its recompute: the window must too.
            attention = new_attention((x,))
            if attention is not None:
                state[2] = (attention_scope, attention)
                stack.enter_context(attention_scope(attention, False))
        yield state


def _checkpoint_mode(layer, swapper = None, training = None, call = None):
    """(no_grad_forward, problem). Matches function identity, not names: functools.wraps copies those."""
    training = getattr(layer, "training", False) if training is None else training
    if not (getattr(layer, "gradient_checkpointing", False) and training):
        return False, None
    forced = getattr(call[0], "_unsloth_non_reentrant_call", None) if call is not None else None
    if callable(forced) and forced(*call[1:]):
        # The class's __call__ checkpoints this call non-reentrantly itself (DeepSeek-V4.1's group-state replay).
        return False, None
    fn, reentrant = getattr(layer, "_gradient_checkpointing_func", None), None
    shims = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    shim_fns = {id(f) for f in (getattr(shims, name, None) for name in _CKPT_SHIMS) if f is not None}
    for _ in range(4):
        if fn is None:
            break
        if isinstance(fn, functools.partial):
            if reentrant is not None or fn.args or set(fn.keywords) - {"use_reentrant"}:
                return False, "a decoder layer's checkpoint has custom options (context_fn and the like)"
            reentrant = fn.keywords.get("use_reentrant")
            fn = fn.func
            continue
        if id(fn) in shim_fns:
            # Unsloth's shims are reentrant whatever use_reentrant says.
            return True, None
        if _stock_checkpoint(fn):
            return reentrant is None or reentrant is True, None
        if _unsloth_non_reentrant(fn):
            return False, None   # grad-mode forward, recompute in backward
        attrs = getattr(fn, "__dict__", None) or {}
        if swapper is not None and attrs.get("_unsloth_block_swap") is swapper and \
                attrs.get("_unsloth_block_swap_wrapper") is fn and reentrant is None:
            fn = fn.__wrapped__
            continue
        break
    return False, "a decoder layer's checkpoint wrapper is not one the window can reproduce"


def _operator_modes_active():
    """TorchFunctionMode / TorchDispatchMode are thread-local, so workers would run without them."""
    for probe in (getattr(torch._C, "_len_torch_function_stack", None),
                  getattr(torch._C, "_len_torch_dispatch_stack", None),
                  getattr(getattr(torch, "_ops", None), "_len_torch_dispatch_stack_pre_dispatch", None)):
        try:
            if probe is not None and probe():
                return True
        except Exception:
            return True
    return False


_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _differs(a, b):
    """Bitwise comparison (NaN-safe) for the same shape and dtype; returns a device-side flag."""
    view = _INT_VIEW.get(a.element_size())
    a, b = a.detach().contiguous(), b.detach().contiguous()
    if view is None or a.dtype.is_complex:
        return a.ne(b).any()
    return a.view(view).ne(b.view(view)).any()


def _split_output(out):
    """(hidden, rebuild, extras); extras are positions of further tensors, which the window turns into leaves."""
    if isinstance(out, torch.Tensor):
        return out, lambda h, replace = None: h, ()
    if type(out) in (tuple, list) and out and isinstance(out[0], torch.Tensor):
        # Tensors nested in containers, computed without gradients, would silently lose their gradient.
        if any(type(o) not in (type(None), bool, int, float, str) and not isinstance(o, torch.Tensor) for o in out[1:]):
            return None, None, ()
        kind, items = type(out), tuple(out)
        extras = tuple(i for i in range(1, len(items)) if isinstance(items[i], torch.Tensor))

        def rebuild(h, replace = None):
            new = list(items)
            new[0] = h
            for i, v in (replace or {}).items():
                new[i] = v
            return kind(new)
        return items[0], rebuild, extras
    return None, None, ()


class _Window:
    def __init__(self, layers, n, swapper, device, streams, provider = None):
        self.layers = list(layers)
        self.provider = provider
        self.L = len(self.layers)
        self.n = n
        self.index = {id(m): i for i, m in enumerate(self.layers)}
        self.swapper = swapper
        self.device = device
        self.streams = streams
        self.input_hooks = []
        self.cv = threading.Condition()
        self.turn = 0
        self.alive = [True] * n
        self.next_layer = [0] * n
        self.last_out = [None] * n
        self.last_version = [None] * n
        self.h0 = [None] * n
        self.saved = [[None] * n for _ in range(self.L)]
        self.gc_calls = [{"n": 0, "rounded": False} for _ in range(n)]
        self.rounded = [[None] * n for _ in range(self.L)]
        self.attention = [[None] * n for _ in range(self.L)]   # (scope, saved-attention frame) per call
        self.routing = [[None] * n for _ in range(self.L)]     # Unsloth MoE routing frame per call, replayed
        # Auxiliary outputs per call, as leaves; extras holds (position, leaf) pairs.
        self.aux = [[None] * n for _ in range(self.L)]
        # Forward graphs of layers run through their own non-reentrant checkpoint: (hidden, {id(leaf): output})
        self.graphs = [[None] * n for _ in range(self.L)]
        # transformers 4.x capture swaps these modules' instance `forward` per call; the window swaps them per turn.
        self.swap_modules, self.swap_ids, self.swap_state = [], set(), [None] * n
        self.call_state = None   # per-call caches the micro-batches keep on decoder modules
        # Layer outputs as leaves: a loss on intermediate hidden states leaves its gradient there for the backward.
        self.outs = [[None] * n for _ in range(self.L)]
        self.results = [None] * n
        self.error = None
        self.abort_reason = None
        self.held = set()
        self.signatures = None   # taken once swap_ids is known
        self.layer_modules = [list(layer.modules()) for layer in self.layers]
        self.layer_devices = [{p.device for p in layer.parameters() if p.is_cuda} for layer in self.layers]
        # Layers whose standard forward runs under grad mode: the no-grad forward must match its recompute.
        self.check_values = [False] * self.L
        # Layers whose standard forward is a non-reentrant checkpoint: the window uses it too.
        self.through_checkpoint = [False] * self.L
        self.in_backward = False
        self.input_used = [False] * n
        # Generator cursors per micro-batch in standard order: at its start, now, and at its end.
        self.rng_start = self.rng_cursor = self.rng_end = None
        self.mappings = _SharedMappings()
        # Per micro-batch {id(leaf): (layer, leaf)}: tensors a layer returned or wrote into per-call state.
        self.carried = [{} for _ in range(n)]
        self.consumed = [{} for _ in range(n)]   # taken by a later layer: a loss part may not also use them
        self.states = [[None] * n for _ in range(self.L)]   # [(state object, items before the call)] per call
        self.state_originals = {}

    def restore_states(self):
        for obj, items in self.state_originals.values():
            _set_state(obj, items)
        self.state_originals.clear()

    def _call_signature(self, l, candidates = None):
        from torch.nn.modules import module as nn_module
        sig = [len(getattr(nn_module, "_global_forward_hooks", ())), len(getattr(nn_module, "_global_forward_pre_hooks", ()))]
        for mod in self.layer_modules[l]:
            # transformers 5.x may install its per-thread capture hooks inside the window, so they are not counted.
            swapped = id(mod) in self.swap_ids
            hooks = mod._forward_hooks
            # Only these modules can hold per-call recorders. Keep their traversal order.
            if candidates is not None and (hooks or swapped):
                candidates.append(mod)
            hooks = sum(not _is_capture_hook(h) for h in hooks.values()) if hooks else 0
            # A swapped module's capture wrappers belong to the micro-batch whose turn it is.
            forward = _unwrapped_forward(mod) if swapped else mod.__dict__.get("forward")
            sig += (hooks, len(mod._forward_pre_hooks), id(forward))
        return tuple(sig)

    # Exactly one worker runs at a time, in micro-batch order.
    def _wait_turn(self, m):
        with self.cv:
            while self.turn != m and self.abort_reason is None:
                self.cv.wait()
            if self.abort_reason is not None:
                raise LayerMajorAbort(self.abort_reason)
        _mirror_pin()
        if self.rng_cursor is not None:
            # This micro-batch's draws continue where its own last ran, not where the previous worker stopped.
            rng_load(self.rng_cursor[m])

    def _next_alive(self, m):
        for k in range(1, self.n + 1):
            j = (m + k) % self.n
            if self.alive[j]:
                return j
        return None

    def _swap_forwards(self, out_m, in_m, l = None):
        """Each micro-batch's model call must see only its own capture wrappers."""
        if self.call_state is not None:
            self.call_state.record(out_m, l)
            if l is None and self.abort_reason is None:
                self.abort_reason = self.call_state.settled()
            if in_m is not None and in_m != out_m:
                self.call_state.load(in_m)
        if not self.swap_modules or in_m is None or in_m == out_m:
            return
        self.swap_state[out_m] = [mod.__dict__.get("forward", _MISSING) for mod in self.swap_modules]
        state = self.swap_state[in_m] or self.swap_originals
        for mod, value in zip(self.swap_modules, state):
            if value is _MISSING:
                mod.__dict__.pop("forward", None)
            else:
                mod.__dict__["forward"] = value

    def _pass_turn(self, m):
        if self.rng_cursor is not None:
            self.rng_cursor[m] = rng_snapshot(self.rng_devices)
        with self.cv:
            nxt = self._next_alive(m)
            self._swap_forwards(m, nxt, self.next_layer[m] - 1)
            self.turn = nxt
            self.cv.notify_all()

    def _abort(self, reason):
        with self.cv:
            if self.abort_reason is None:
                self.abort_reason = reason
            self.cv.notify_all()
        raise LayerMajorAbort(reason)

    def layer_call(self, layer, orig_call, args, kwargs):
        m = _TLS.micro
        l = self.index.get(id(layer))
        if l is None:
            # Another model's layer of the same class (a reference model): not part of the window.
            return orig_call(layer, *args, **kwargs)
        if l != self.next_layer[m]:
            self._abort(f"micro-batch {m} called decoder layer {l} where layer {self.next_layer[m]} was due")
        if not torch.is_grad_enabled():
            self._abort("a decoder layer ran with gradients off (a checkpoint around the layer call)")
        h, where = _hidden(args, kwargs)
        if h is None:
            self._abort("a decoder layer call without a hidden_states tensor")
        if l > 0 and (h is not self.last_out[m] or h._version != self.last_version[m]):
            self._abort("the hidden states changed between two decoder layers")
        if where == 0:
            others = (args[1:], kwargs)
        else:
            others = (args, {k: v for k, v in kwargs.items() if k != where})
        states = {}
        for v in (*others[0], *others[1].values()):
            if _state_object(v):
                states.setdefault(id(v), (v, dict(v.items())))
        states = list(states.values())
        for obj, items in states:
            self.state_originals.setdefault(id(obj), (obj, items))
        # A gradient on a window-published leaf rolls the window back; each carried leaf is handled by its own layer.
        carried = self.carried[m]
        own = self.mappings.published_ids | set(carried)
        if _needs_grad(tuple(items for _, items in states), skip = own):
            self._abort("a per-call state object passed to the decoder layers holds a tensor from outside the "
                        "window that needs gradients")
        if _needs_grad(others, skip = own):
            first = h if l == 0 else self.h0[m]
            if first is None or not first.is_leaf or isinstance(first, torch.nn.Parameter) or \
                    _grad_observable(others, {id(first)} | self.mappings.published_ids, skip = set(carried)):
                self._abort("a decoder layer input other than the hidden states needs gradients that reach a "
                            "trained weight (such as Gemma 4's per-layer inputs with a trainable projection)")
            # Detached so the recompute does not backpropagate into the input side once per layer.
            if where == 0:
                args = (args[0],) + _detach_tensors(tuple(args[1:]), skip = set(carried))
            else:
                args = _detach_tensors(tuple(args), skip = set(carried))
            kwargs = {k: (v if k == where else _detach_tensors(v, skip = set(carried))) for k, v in kwargs.items()}
            others = (args[1:], {k: v for k, v in kwargs.items() if k != where}) if where == 0 else \
                (args, {k: v for k, v in kwargs.items() if k != where})
        # Plain dicts / UserDicts passed directly become recording copies; other non-empty mappings or lists abort.
        shared, bad = [], []
        if where == 0:
            args = (args[0],) + tuple(self._share(a, shared, bad) for a in args[1:])
        else:
            args = tuple(self._share(a, shared, bad) for a in args)
        kwargs = {k: (v if k == where else self._share(v, shared, bad)) for k, v in kwargs.items()}
        empties = []
        plain = [v for v in (*(args[1:] if where == 0 else args), *(v for k, v in kwargs.items() if k != where))
                 if not any(v is entry[0] for entry in shared)]
        if _shared_state(tuple(plain), empties = empties):
            self._abort("a decoder layer input is a mapping or list (state shared between layers, such as shared KV)")
        if _operator_modes_active():
            self._abort("a TorchFunctionMode / TorchDispatchMode is active inside the micro-batch")
        if _saved_tensor_hooks_active():
            # The window's decoder replay would bypass these hooks.
            self._abort("saved-tensor hooks are active inside the micro-batch")
        candidates = []
        if self._call_signature(l, candidates) != self.signatures[l]:
            # Per-call output recorders would collect every interleaved micro-batch's outputs.
            self._abort("a decoder layer's forward or hooks changed during the window (output recorders)")
        if l == 0 and h.requires_grad:
            self.h0[m] = h
            # A loss part that backpropagates into the input-side graph directly would consume it first.
            self.input_hooks.append(h.register_hook(functools.partial(self._input_grad, m)))
        # Same requires_grad as a reentrant checkpoint's no-grad forward input (compiled guards).
        x = h.detach().requires_grad_(h.requires_grad)
        if _contains_cache((*others[0], *others[1].values())):
            # The recompute would update a live cache a second time.
            self._abort("a decoder layer call with a live KV cache")
        no_grad_forward, problem = _checkpoint_mode(layer, self.swapper, call = (orig_call, args, kwargs))
        if problem is not None:
            self._abort(problem)
        if no_grad_forward and (where != 0 or not h.requires_grad):
            # A reentrant checkpoint only yields gradients from a positional input needing them: standard gets none here.
            self._abort("a reentrant checkpoint without a positional hidden state that needs gradients")
        self.check_values[l] = self.check_values[l] or not no_grad_forward
        kwargs = _uncached(layer, dict(kwargs))
        args2, kwargs2 = _with_hidden(args, kwargs, where, x)
        devices = self.layer_devices[l] | ({x.device} if x.is_cuda else set())
        self.saved[l][m] = (args2, kwargs2, where, _autocast_state(), _rng_state(sorted(devices, key = str)))
        if states:
            self.states[l][m] = states
        if m == 0 and self.swapper is not None:
            self.swapper.hold(l)
            self.held.add(l)
        collectors = self._collectors(candidates)
        before = [_record_counts(c) for c, _ in collectors]
        with ExitStack() as forward:
            # Entered inside the stack: a context that fails to enter leaves none of the earlier ones behind.
            if no_grad_forward:
                # Standard training runs a reentrant checkpoint's forward without gradients.
                forward.enter_context(torch.no_grad())
                forward.enter_context(_checkpointing_off(layer))
                frames = forward.enter_context(_unsloth_frames(layer, x, self.swapper, calls = self.gc_calls[m],
                                                               last = l == self.L - 1))
            else:
                # Runs through the layer's own checkpoint, so compiled blocks run standard training's graph.
                forward.enter_context(torch.enable_grad())
                frames = [None, None, None, False, None]
                self.through_checkpoint[l] = bool(getattr(layer, "gradient_checkpointing", False) and layer.training)
            if frames[0] is not None:
                self._abort(frames[0])
            _mirror_pin()
            # saved[l][m] already holds this exact input until its backward.
            _TLS.held_input = None if no_grad_forward else x
            try:
                with _no_compiles():
                    out = orig_call(layer, *args2, **kwargs2)
            finally:
                _TLS.held_input = None
        if any(len(c) for c in empties):
            for c in empties:
                c.clear()   # they were empty: the standard retry must find them so
            self._abort("a decoder layer wrote into a mapping or list passed to every layer (shared KV states)")
        if bad:
            self._abort("a decoder layer read a mapping entry another decoder layer wrote (shared KV states)")
        for _, real, copy, written in shared:
            if not self.mappings.commit(real, copy, written):
                self._abort("a decoder layer removed entries from a mapping passed to every layer")
        written = []
        for si, (obj, prior) in enumerate(states):
            now = dict(obj.items())
            if any(k not in now for k in prior):
                self._abort("a decoder layer removed entries from a per-call state object passed to every layer")
            for k, v in now.items():
                if prior.get(k, _MISSING) is v:
                    continue
                if no_grad_forward:
                    self._abort("a decoder layer wrote into a per-call state object under a reentrant checkpoint")
                if isinstance(v, torch.Tensor) and v.requires_grad:
                    leaf = v.detach().requires_grad_(True)
                    obj.update({k: leaf})
                    written.append((si, k, leaf, v))
        if frames[4] is not None:
            # Recompute from the rounded input, as standard training does.
            self.saved[l][m] = _with_hidden(args2, kwargs2, where, x.detach().to(frames[4])) + self.saved[l][m][2:]
            self.rounded[l][m] = x.dtype
        if frames[1] is not None and frames[1].entries:
            # Standard training's Unsloth checkpoint replays this routing in its recompute.
            self.routing[l][m] = frames[1]
        self.attention[l][m] = frames[2]
        out_h, rebuild, extras = _split_output(out)
        if out_h is None:
            self._abort("a decoder layer output that is not the hidden states (or a tuple led by them)")
        self.saved[l][m] += (_output_metadata(out),)
        keep_graph = self.through_checkpoint[l] and out_h.grad_fn is not None
        replace = self._aux_leaves(l, m, collectors, before, out, extras, x,
                                   grads = not no_grad_forward, shim = frames[3], keep_graph = keep_graph,
                                   layer = layer, args = (args2, kwargs2))
        if written:
            aux = self.aux[l][m]
            if aux is None:
                aux = self.aux[l][m] = {"records": [], "recorders": [], "extras": [], "originals": {}}
            aux["states"] = [(si, k, leaf) for si, k, leaf, _ in written]
            if keep_graph:
                aux["originals"].update({id(leaf): v for _, _, leaf, v in written if v.grad_fn is not None})
        for leaf in (*replace.values(), *(leaf for _, _, leaf, _ in written)):
            carried[id(leaf)] = (l, leaf)
        for t in _tensors((args2, kwargs2), tuple(items for _, items in states)):
            if id(t) in carried and carried[id(t)][1] is t:
                self.consumed[m][id(t)] = t
        if keep_graph:
            aux = self.aux[l][m]
            self.graphs[l][m] = (out_h, dict(aux["originals"]) if aux is not None else {})
        if l in self.held and m == self.n - 1:
            self.held.discard(l)
            self.swapper.unhold(l)
        if m == self.n - 1 and self.provider is not None:
            self.provider.forward_end(l)
        if l == self.L - 1 and m == self.n - 1 and self.agreement.stage == 0:
            # Vote before any loss part issues its own collectives.
            if not self.agreement.vote(self.abort_reason is None):
                self._abort(_DISAGREE)
        _STATS["layer_calls"] += 1
        self.next_layer[m] = l + 1
        # Made a leaf in place if possible, so references kept inside the call (hidden-state capture) hold the leaf.
        leaf = out_h.requires_grad_(True) if out_h is not x and out_h.is_leaf else out_h.detach().requires_grad_(True)
        self.outs[l][m] = leaf
        out = rebuild(leaf, replace)
        self.last_out[m], self.last_version[m] = leaf, leaf._version
        self._pass_turn(m)
        self._wait_turn(m)
        return out

    def _share(self, value, shared, bad):
        if not _SharedMappings.accepted(value):
            return value
        entry = self.mappings.wrap(value, bad)
        shared.append(entry)
        return entry[0]

    def _collectors(self, candidates):
        """[(collector, recorders)] recording this thread's micro-batch; recorders is None for transformers 5.x."""
        out = []
        active = _capture_collector()
        if active is not None:
            out.append((active, None))
        me = threading.get_ident()
        for mod in candidates:
            for hook in mod._forward_hooks.values():
                rec = getattr(hook, "_unsloth_router_recorder", None)
                if rec is not None and rec[0] == me and isinstance(rec[1], list):
                    out.append(({"router_logits": rec[1]}, [(mod, "router_logits", "hook")]))
        if self.swap_ids:
            found = {}
            for mod in candidates:
                if id(mod) not in self.swap_ids:
                    continue
                # check_model_inputs stacks one capture wrapper per recorded key on the instance forward.
                fn = mod.__dict__.get("forward")
                for _ in range(8):
                    cv = _capture_wrapper_vars(fn) if fn is not None else None
                    if cv is None:
                        break
                    found.setdefault(id(cv["collected_outputs"]), (cv["collected_outputs"], []))[1].append(
                        (mod, cv["key"], cv["index"]))
                    fn = cv["orig_forward"]
            out.extend(found.values())
        return out

    def _aux_leaves(self, l, m, collectors, before, out, extras, x, grads, shim, keep_graph = False, layer = None,
                    args = None):
        """Turn auxiliary outputs into leaves where standard training differentiates them; returns {position: leaf}."""
        records, recorders, replace, made, originals = [], [], {}, {}, {}
        # Turning a tensor from before the call into a leaf in place would change it outside the window.
        # Recorders only accept tensors requiring grad and reject leaves.
        # Only tuple extras under no_grad can need this in-place alias check.
        check_alias = extras and not grads
        existing = {id(x)}
        if check_alias and layer is not None:
            existing.update(id(t) for t in (*layer.parameters(), *layer.buffers()))
        pending = [args] if check_alias and args is not None else []
        while pending:
            o = pending.pop()
            if isinstance(o, torch.Tensor):
                existing.add(id(o))
            elif isinstance(o, (tuple, list)):
                pending.extend(o)
            elif isinstance(o, Mapping):
                pending.extend(o.values())

        def leafify(t):
            if id(t) in made:
                return made[id(t)]
            if t is x or (t.requires_grad and t.is_leaf):
                self._abort("a decoder layer recorded an auxiliary output that already needs gradients (it aliases "
                            "an input)")
            # Outputs with a graph and tensors from before the call get a detached leaf; fresh ones change in place.
            fresh = t.is_leaf and id(t) not in existing
            made[id(t)] = t.requires_grad_(True) if fresh else t.detach().requires_grad_(True)
            if keep_graph and made[id(t)] is not t and t.grad_fn is not None:
                originals[id(made[id(t)])] = t
            return made[id(t)]

        for ci, ((sink, recs), counts) in enumerate(zip(collectors, before)):
            recorders.append(recs)
            for key, now in _record_counts(sink).items():
                start = counts.get(key, 0)
                for j, t in enumerate(tuple(sink[key])[start:now]):
                    # Under grad mode, a recorded tensor without gradients has none in standard training either.
                    if grads and isinstance(t, torch.Tensor) and t.is_floating_point() and t.requires_grad:
                        leaf = leafify(t)
                        if leaf is not t:
                            if isinstance(sink[key], list):
                                sink[key][start + j] = leaf
                            else:   # transformers 4.x keeps tuples
                                sink[key] = sink[key][:start + j] + (leaf,) + sink[key][start + j + 1:]
                        records.append((ci, key, j, leaf))
        if extras:
            if shim:
                self._abort("a decoder layer returns tensors besides the hidden states under Unsloth's checkpoint "
                            "shim, whose backward differentiates only the hidden states")
            for i in extras:
                t = out[i]
                if not isinstance(t, torch.Tensor) or not t.is_floating_point():
                    continue
                if grads and not t.requires_grad:
                    continue   # frozen under grad mode: no gradient in standard training either
                if id(t) in made:
                    replace[i] = made[id(t)]
                    continue
                fresh = t.is_leaf and not t.requires_grad and id(t) not in existing
                replace[i] = t.requires_grad_(True) if fresh else t.detach().requires_grad_(True)
                made[id(t)] = replace[i]
                if keep_graph and replace[i] is not t and t.grad_fn is not None:
                    originals[id(replace[i])] = t
        if records or replace:
            self.aux[l][m] = {"records": records, "recorders": recorders,
                              "extras": list(replace.items()), "originals": originals}
        return replace

    @contextmanager
    def _capture(self, aux):
        records = aux["records"] if aux is not None else ()
        if not records:
            with _collector_replayed():
                yield None
            return
        keys = {}
        for ci, key, _, _ in records:
            keys.setdefault(ci, set()).add(key)
        sinks = {ci: {k: [] for k in ks} for ci, ks in keys.items()}
        installed = []
        token, var = None, None
        try:
            for ci, recs in enumerate(aux["recorders"]):
                if ci not in sinks:
                    continue
                if recs is None:
                    var = getattr(sys.modules.get("transformers.utils.output_capturing"), "_active_collector", None)
                    token = var.set(sinks[ci])
                    continue
                for mod, key, index in recs:
                    if key not in sinks[ci]:
                        continue
                    if index == "hook":
                        sink, owner = sinks[ci][key], threading.get_ident()

                        def record(module, args, output, sink = sink, owner = owner):
                            if threading.get_ident() == owner:
                                sink.append(output[0] if isinstance(output, tuple) else output)
                        record._unsloth_router_recorder = (owner, sink)   # so a tiled router joins its tiles
                        handle = mod.register_forward_hook(record)
                        installed.append((None, handle))
                        continue
                    before = mod.__dict__.get("forward", _MISSING)
                    mod.__dict__["forward"] = _capture_wrapper(mod.forward, sinks[ci][key], index)
                    installed.append((before, mod))
            yield sinks
        finally:
            for before, mod in reversed(installed):
                if before is None:
                    mod.remove()
                elif before is _MISSING:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.__dict__["forward"] = before
            if var is not None:
                var.reset(token)

    def _input_grad(self, m, grad):
        if not self.in_backward:
            self.input_used[m] = True

    def _worker(self, m, fn):
        _TLS.window, _TLS.micro = self, m
        try:
            self._wait_turn(m)
            with ExitStack() as stack:
                if self.device is not None and self.device.type == "cuda":
                    # Current streams are thread-local: enter the caller's so its inputs are ordered before these kernels.
                    for stream in self.streams:
                        stack.enter_context(torch.cuda.stream(stream))
                    stack.enter_context(torch.cuda.device(self.device))
                # Grad mode and autocast are thread-local: the caller's apply to its micro-batches.
                stack.enter_context(torch.set_grad_enabled(self.caller_grad))
                stack.enter_context(_autocast(self.caller_autocast))
                self.results[m] = fn()
            if self.next_layer[m] != self.L and self.abort_reason is None:
                with self.cv:
                    self.abort_reason = (f"micro-batch {m} ran {self.next_layer[m]} of {self.L} decoder layers")
        except LayerMajorAbort as e:
            # A micro-batch may raise this without _abort: the window must not count as complete.
            with self.cv:
                if self.abort_reason is None:
                    self.abort_reason = str(e) or f"micro-batch {m} aborted the window"
        except RuntimeError as e:
            # The model writes in place into a layer output between layers (a leaf here): no window.
            inplace = "leaf Variable that requires grad" in str(e)
            with self.cv:
                if self.error is None and not inplace:
                    self.error = e
                if self.abort_reason is None:
                    self.abort_reason = ("the model writes in place into the hidden states between layers" if inplace
                                         else f"micro-batch {m} raised {type(e).__name__}: {e}")
        except BaseException as e:
            with self.cv:
                if self.error is None:
                    self.error = e
                if self.abort_reason is None:
                    self.abort_reason = f"micro-batch {m} raised {type(e).__name__}: {e}"
        finally:
            _TLS.window = None
            try:
                if self.rng_cursor is not None and self.turn == m:
                    self.rng_end[m] = rng_snapshot(self.rng_devices)
            except BaseException as e:
                with self.cv:
                    if self.error is None:
                        self.error = e
                    if self.abort_reason is None:
                        self.abort_reason = f"micro-batch {m} could not save its generator state ({type(e).__name__})"
            with self.cv:
                self.alive[m] = False
                nxt = self._next_alive(m)
                self._swap_forwards(m, nxt)
                self.turn = nxt
                self.cv.notify_all()

    def backward(self, orig_calls, first = 0):
        self.in_backward = True
        if first:
            for table in (self.saved, self.outs, self.aux, self.graphs, self.attention, self.routing, self.states):
                table[:first] = [None] * first
        self.carried = self.consumed = None
        _provider_call(self.provider, "backward_start")
        g = [None] * self.n
        # Per-device flags, where standard runs in grad mode: a differing recompute would train another function.
        differs = {}
        for l in range(self.L - 1, first - 1, -1):
            layer = self.layers[l]
            orig_call = orig_calls[type(layer)]
            if self.swapper is not None:
                self.swapper.hold(l)
            try:
                for m in range(self.n):
                    saved, self.saved[l][m] = self.saved[l][m], None
                    attention, self.attention[l][m] = self.attention[l][m], None
                    routing, self.routing[l][m] = self.routing[l][m], None
                    aux, self.aux[l][m] = self.aux[l][m], None
                    states, self.states[l][m] = self.states[l][m], None
                    leaf, self.outs[l][m] = self.outs[l][m], None
                    # The loss part's gradient on the last output, or a loss on an intermediate one.
                    extra = leaf.grad if leaf is not None else None
                    if extra is not None:
                        g[m] = extra if g[m] is None else g[m] + extra
                    del extra
                    if self.call_state is not None and self.call_state.keys:
                        self.call_state.load(m)   # its per-call caches, read by the recompute
                    wanted = _aux_wanted(aux, self.check_values[l], hidden = leaf)
                    if saved is None or (g[m] is None and not any(a.grad is not None for *_, a in wanted)):
                        del leaf, aux, wanted
                        continue
                    args2, kwargs2, where, ac, rng, metadata = saved
                    x = args2[0] if where == 0 else kwargs2[where]
                    rounded, self.rounded[l][m] = self.rounded[l][m], None
                    if rounded is not None:
                        x = x.to(rounded)
                        args2, kwargs2 = _with_hidden(args2, kwargs2, where, x)
                    kept, self.graphs[l][m] = self.graphs[l][m], None
                    if kept is not None:
                        # Backpropagating the kept graph runs the checkpoint's own recompute, as in standard accumulation.
                        out_h, originals = kept
                        roots, grads = ([out_h], [g[m]]) if g[m] is not None else ([], [])
                        for _, a in wanted:
                            if a.grad is not None:
                                if id(a) not in originals:
                                    raise _ReplayAbort("an auxiliary output of a checkpointed layer has no graph")
                                roots.append(originals[id(a)])
                                grads.append(a.grad)
                        del leaf, wanted, aux, kept, originals, states
                        torch.autograd.backward(roots, grads)
                        del roots, grads, out_h
                        _STATS["recomputes"] += 1
                        g[m] = x.grad
                        del x, args2, kwargs2, saved
                        continue
                    x.requires_grad_(True)
                    for obj, items in states or ():
                        _set_state(obj, items)
                    # Grad-mode value checks read the output; aux and state replays may have outside readers.
                    unread = (
                        self.swapper is not None
                        and self.provider is None
                        and not self.check_values[l]
                        and aux is None
                        and not states
                    )
                    with torch.enable_grad(), _autocast(ac), \
                            (nullcontext() if self.through_checkpoint[l] else _checkpointing_off(layer)), _replay_rng(rng), \
                            (nullcontext() if self.through_checkpoint[l] else _recompute_marker(layer, orig_call, unread)), \
                            (attention[0](attention[1], True) if attention is not None else nullcontext()), \
                            _routing_replay(routing), self._capture(aux) as sinks:
                        out = orig_call(layer, *args2, **kwargs2)
                    out_h, _, _ = _split_output(out)
                    if out_h is None or not out_h.requires_grad or leaf is None or \
                            (out_h.shape, out_h.dtype, out_h.device) != (leaf.shape, leaf.dtype, leaf.device):
                        raise _ReplayAbort("a decoder recompute returned an output its forward did not")
                    if self.check_values[l] and _output_metadata(out) != metadata:
                        raise _ReplayAbort("a decoder recompute changed the layer's output metadata")
                    roots, grads = ([out_h], [g[m]]) if g[m] is not None else ([], [])
                    r = a = None
                    pairs = [(out_h, leaf)]
                    for where_aux, a in wanted:
                        r = _recomputed_aux(out, sinks, where_aux, states)
                        if r is None or not r.requires_grad or (r.shape, r.dtype, r.device) != (a.shape, a.dtype, a.device):
                            raise _ReplayAbort("a decoder recompute did not reproduce an auxiliary output (router logits)")
                        pairs.append((r, a))
                        if a.grad is not None:
                            roots.append(r)
                            grads.append(a.grad)
                    if self.check_values[l]:
                        with torch.no_grad():
                            for r, a in pairs:
                                flag = _differs(r, a)
                                prev = differs.get(flag.device)
                                differs[flag.device] = flag if prev is None else prev.logical_or_(flag)
                        del flag, prev
                    del leaf, pairs, wanted, aux, sinks, r, a, states
                    torch.autograd.backward(roots, grads)
                    del roots, grads
                    _STATS["recomputes"] += 1
                    g[m] = x.grad
                    del out, out_h, x, args2, kwargs2, saved
                _provider_call(self.provider, "backward_end", l)
            finally:
                if self.swapper is not None:
                    self.swapper.unhold(l)
        mismatch = any(bool(flag) for flag in differs.values())
        differs.clear()
        # Runs even after a local mismatch: other ranks run these backwards and their collectives before the vote.
        for m in range(self.n):
            if not first and self.h0[m] is not None and g[m] is not None:
                torch.autograd.backward(self.h0[m], g[m])
                _provider_call(self.provider, "input_backward_end", m)
        self.h0 = [None] * self.n
        if mismatch:
            error = _ReplayAbort("a decoder recompute changed the hidden states its forward produced")
            error.after_collectives = True   # every backward ran: all ranks reach the commit vote
            raise error


def _record_counts(sink):
    return {k: len(v) for k, v in sink.items() if k not in _RECORD_SKIP and isinstance(v, (list, tuple))}


def _capture_wrapper(fn, sink, index):
    def forward(*args, **kwargs):
        output = fn(*args, **kwargs)
        if not isinstance(output, tuple):
            sink.append(output)
        elif output[index] is not None:
            sink.append(output[index])
        return output
    forward._unsloth_record_sink = sink
    return forward


def _aux_wanted(aux, check, hidden = None):
    """Keeps the leaves the loss reached (all when checking), each once: a shared leaf's .grad holds both uses."""
    if aux is None:
        return []
    out = [(("rec", ci, key, j), a) for ci, key, j, a in aux["records"]]
    out += [(("out", i), a) for i, a in aux["extras"]]
    out += [(("state", si, k), a) for si, k, a in aux.get("states", ())]
    seen, unique = set(), []
    for w, a in out:
        if a is not hidden and id(a) not in seen and (check or a.grad is not None):
            seen.add(id(a))
            unique.append((w, a))
    return unique


def _recomputed_aux(out, sinks, where, states = None):
    try:
        if where[0] == "out":
            return out[where[1]]
        if where[0] == "state":
            return dict(states[where[1]][0].items()).get(where[2])
        return sinks[where[1]][where[2]][where[3]]
    except (KeyError, IndexError, TypeError):
        return None


@contextmanager
def _routing_replay(frame):
    gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    scope = getattr(gc, "_checkpoint_routing_scope", None)
    if frame is None or scope is None:
        yield
        return
    with scope(frame, True):
        yield


class _Workers:
    """Long-lived: a fresh thread pays CUDA library set-up on its first launches."""
    def __init__(self):
        self.lock = threading.Lock()
        self.queues = []

    def _loop(self, q):
        while True:
            job = q.get()
            if job is None:
                return
            window, m, fn, done = job
            try:
                window._worker(m, fn)
            finally:
                # An idle worker must not keep the last step's model, trainer and batch alive.
                job = window = fn = None
                done.set()

    def run(self, window, fns, events):
        """Submits under the window's lock: no worker enters the model until every job is in."""
        import queue
        with self.lock:
            while len(self.queues) < len(fns):
                q = queue.SimpleQueue()
                threading.Thread(target = self._loop, args = (q,), daemon = True,
                                 name = f"unsloth-layer-major-{len(self.queues)}").start()
                self.queues.append(q)
            queues = self.queues[:len(fns)]
        with window.cv:
            try:
                for m, (q, fn) in enumerate(zip(queues, fns)):
                    done = threading.Event()
                    q.put((window, m, fn, done))
                    events.append(done)
            except BaseException:
                if window.abort_reason is None:
                    window.abort_reason = "interrupted while submitting micro-batches"
                window.cv.notify_all()
                raise


_WORKERS = _Workers()


@contextmanager
def _intercept(window, layers):
    """Affects only the window's worker threads; each interceptor handles instances of exactly its class."""
    orig_calls = {cls: cls.__call__ for cls in {type(layer) for layer in layers}}
    patched = []
    try:
        for cls, orig in orig_calls.items():
            patched.append((cls, "__call__" in cls.__dict__, orig))

            def call(self, *args, _cls = cls, _orig = orig, **kwargs):
                w = getattr(_TLS, "window", None)
                if w is None or type(self) is not _cls:
                    return _orig(self, *args, **kwargs)
                return w.layer_call(self, _orig, args, kwargs)

            cls.__call__ = call
        yield orig_calls
    finally:
        for cls, had, orig in reversed(patched):
            if had:
                cls.__call__ = orig
            elif "__call__" in cls.__dict__:
                del cls.__call__


_WINDOW_LOCK = threading.Lock()
# A fork child inherits the workers' queues but not their threads.
_WINDOW_PID = os.getpid()


def run_layer_major(layers, micro_fns, swapper = None, model = None, agree = None, rng_plan = None, rng_trace = None,
                    provider = None):
    """Run `micro_fns` (one full training step per micro-batch: forward, loss, its scaling and backward) layer-major
    over `layers`. Returns (results, None) with every gradient accumulated, or (None, reason) after a safe abort or
    refusal: every trainable gradient of `model` (and of `layers`) and the RNG state are as they were, so the caller
    can run the same micro-batches the standard way. A real error in a micro-batch is raised. One window per process
    at a time: a concurrent caller is refused (the decoder classes and the worker pool are shared).

    Data parallel needs `agree` (see _Agreement): all ranks keep or all roll back. Micro-batches must not reduce
    gradients (run them on the module inside DDP); the caller reduces after the window.

    Random draws: micro-batch m starts from the state standard accumulation gives it, the window's start moved on by
    `rng_plan[0] + ... + rng_plan[m - 1]` (rng_consumption of each micro-batch's standard training step; None: no
    draws). A micro-batch that ends anywhere else rolls the window back ("random draws of micro-batch ..."), so a
    wrong or missing plan costs a standard retry, never different numerics. `rng_trace`, a list, receives each
    micro-batch's (start, end) snapshots (see rng_consumption)."""
    agreement = _Agreement(agree, backward = bool(getattr(provider, "vote_before_backward", False)))

    def refuse(why):
        if agreement.stage == 0:
            # Other ranks' forwards still issue their layout's collectives before the forward vote.
            _provider_call(provider, "drain")
        agreement.close()
        return None, why

    if os.getpid() != _WINDOW_PID:
        return refuse("layer-major workers cannot be reused after fork")
    if model is None:
        return refuse("layer-major accumulation needs the full model (gradient rollback)")
    if not _WINDOW_LOCK.acquire(blocking = False):
        return refuse("another layer-major window is running in this process")
    try:
        reset = getattr(swapper, "reset", None)
        try:
            results, why = _run_layer_major(layers, micro_fns, swapper, model, agreement, rng_plan, rng_trace,
                                            provider = provider)
        except BaseException:
            if reset is not None:
                reset()
            raise
        if results is None:
            if reset is not None:
                reset()       # an interrupted window leaves blocks pending
            return refuse(why)
        return results, why
    finally:
        _CALL_STATE[0] = None
        _WINDOW_LOCK.release()


def _decoder_forward_hooks(layers, swapper, provider = None):
    from torch.nn.modules import module as nn_module

    if getattr(nn_module, "_global_forward_pre_hooks", None) or getattr(nn_module, "_global_forward_hooks", None):
        return True
    own = {handle.id for handle in getattr(swapper, "handles", ()) if hasattr(handle, "id")}
    owns = getattr(provider, "owns_hook", None)

    def owned(i, h):
        return i in own or (owns is not None and owns(h))

    for layer in layers:
        for module in layer.modules():
            if any(not owned(i, h) for i, h in module._forward_pre_hooks.items()):
                return True
            # Output capture hooks are per thread and router replay hooks are reproduced, so both are allowed.
            if any(not owned(i, h) and not _is_capture_hook(h) and not getattr(h, "_unsloth_router_replay", False)
                   for i, h in module._forward_hooks.items()):
                return True
    return False


def _tied_trainable_io(model):
    """The window adds all head gradients before any embedding gradient; standard accumulation interleaves them."""
    get_in, get_out = getattr(model, "get_input_embeddings", None), getattr(model, "get_output_embeddings", None)
    if not (callable(get_in) and callable(get_out)):
        return False
    try:
        emb, head = get_in(), get_out()
    except (NotImplementedError, AttributeError):
        return False
    if emb is None or head is None:
        return False
    trainable = {id(p) for p in emb.parameters() if p.requires_grad}
    return any(id(p) in trainable for p in head.parameters())


_BUFFER_SNAPSHOT_MAX = 256 * 2**20


class _BufferGuard:
    """Buffer bindings, versions and values, to detect writes and roll back; inference tensors: binding only."""
    def __init__(self, layers):
        self.bindings, seen, self.values = [], set(), []
        for layer in layers:
            for module in layer.modules():
                if id(module) in seen:
                    continue
                seen.add(id(module))
                self.bindings.append((module, dict(module._buffers),
                                      set(getattr(module, "_non_persistent_buffers_set", ()))))
        unique = {}
        for _, slots, _ in self.bindings:
            for b in slots.values():
                if b is not None:
                    unique.setdefault(id(b), b)
        self.unique = list(unique.values())

    def too_large(self):
        return sum(b.numel() * b.element_size() for b in self.unique) > _BUFFER_SNAPSHOT_MAX

    def snapshot(self):
        self.values = [(b, b._version, b.detach().clone()) for b in self.unique if not b.is_inference()]

    def changed(self):
        for module, slots, persistent in self.bindings:
            now = module._buffers
            if now.keys() != slots.keys() or any(now[k] is not v for k, v in slots.items()) or \
                    set(getattr(module, "_non_persistent_buffers_set", ())) != persistent:
                return True
        return any(b._version != version for b, version, _ in self.values)

    def restore(self):
        for module, slots, persistent in self.bindings:
            if module._buffers.keys() != slots.keys() or any(module._buffers[k] is not v for k, v in slots.items()):
                module._buffers.clear()
                module._buffers.update(slots)
            if hasattr(module, "_non_persistent_buffers_set"):
                module._non_persistent_buffers_set.clear()
                module._non_persistent_buffers_set.update(persistent)
        with torch.no_grad():
            for b, version, copy in self.values:
                if b._version != version:
                    b.copy_(copy)

def _run_layer_major(layers, micro_fns, swapper, model, agreement, rng_plan = None, rng_trace = None, provider = None):
    n = len(micro_fns)
    if n < 1 or not len(layers):
        return None, "nothing to run"
    if agreement.agree is None and torch.distributed.is_available() and torch.distributed.is_initialized() and \
            torch.distributed.get_world_size() > 1:
        # DDP would reduce before the decoder backward exists, and ranks could disagree on rollback.
        return None, "distributed training (gradient reduction would miss the decoder backward)"
    if model is not None and _tied_trainable_io(model):
        return None, "the input embedding and the output head share a trainable weight"
    if _kv_shared_layers(layers):
        # A consumer layer replays before its producer and would read the producer's no-grad key / value states.
        return None, "decoder layers share key / value states (KV sharing)"
    if _operator_modes_active():
        return None, "a TorchFunctionMode / TorchDispatchMode is active (the workers would run without it)"
    if _decoder_forward_hooks(layers, swapper, provider):
        # Standard checkpointing runs these hooks once around the forward; the window calls each layer twice.
        return None, "a decoder layer has forward hooks the window cannot reproduce"
    if _saved_tensor_hooks_active():
        # Saved-tensor hooks are thread-local: workers would run without them.
        return None, "saved-tensor hooks are active (activation offloading)"
    # Loss parts must not write decoder gradients: they would land before every recompute contribution.
    decoder, seen_dec, first = [], set(), 0
    for index, layer in enumerate(layers):
        for p in layer.parameters():
            if not p.requires_grad:
                continue
            if id(p) in seen_dec:
                # Standard accumulation adds contributions micro-batch by micro-batch, the window layer by layer.
                return None, "decoder layers share a trainable weight"
            seen_dec.add(id(p))
            if not decoder:
                first = index
            decoder.append(p)
    # A loss part can also write gradients directly, so an abort restores them all.
    params, seen = [], set()
    for owner in ([model] if model is not None else []) + list(layers):
        for p in owner.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    try:
        outside = [(p, None if p.grad is None else p.grad.clone()) for p in params]
    except out_of_memory_errors():
        return None, "out of memory while saving the gradients a window would have to restore"
    if _compiles_unguarded():
        return None, "this torch has no torch.compiler.set_stance (2.6+) to keep a window from compiling"
    buffers = _BufferGuard(layers)
    if buffers.too_large():
        return None, f"over {_BUFFER_SNAPSHOT_MAX >> 20} MiB of decoder buffers to keep for a rollback"
    try:
        buffers.snapshot()
    except out_of_memory_errors():
        return None, "out of memory while saving the decoder buffers a window would have to restore"
    rng = _all_rng_state()
    watched = [(p, p.grad, None if p.grad is None else p.grad._version) for p in decoder]

    def restore():
        # The layout goes first: its pending collectives must settle before gradients are restored.
        _provider_call(provider, "rollback")
        if _CALL_STATE[0] is not None:
            _CALL_STATE[0].load(None)   # a stale per-call cache would reach the standard retry
        for p, g in outside:
            p.grad = g
        buffers.restore()
        _set_all_rng_state(rng)   # draws made by the abandoned window (NEFTune noise, dropout) are not consumed

    def roll_back(reason):
        restore()
        _STATS["aborts"] += 1
        _STATS["last_abort"] = reason
        return None, reason

    scope = getattr(swapper, "layer_major_window", None)
    if first and (scope is None or agreement.agree is not None or provider is not None or seen != seen_dec
                  or getattr(model, "_unsloth_frozen_prefix", None) is None
                  or getattr(layers, "_unsloth_block_swap", None) is not swapper
                  or os.environ.get("UNSLOTH_FROZEN_PREFIX_SKIP", "1") == "0"):
        first = 0
    try:
        with scope() if scope is not None else nullcontext():
            results, why = _execute_window(layers, micro_fns, swapper, model, n, watched, roll_back, agreement,
                                           rng_plan, rng_trace, buffer_guard = buffers, provider = provider,
                                           first = first)
        if results is not None:
            _provider_call(provider, "finish")
            if scope is not None:
                try:
                    swapper._end_step()
                except out_of_memory_errors():
                    # Only the optional prefetch for the next step ran out: the step's gradients are complete.
                    reset = getattr(swapper, "reset", None)
                    if reset is not None:
                        reset()
            _STATS["windows"] += 1
            _STATS["micro_batches"] += n
        return results, why
    except BaseException:
        # A caller that catches this must not inherit a partial accumulation or consumed RNG draws.
        restore()
        raise


def _execute_window(layers, micro_fns, swapper, model, n, watched, roll_back, agreement, rng_plan = None,
                    rng_trace = None, buffer_guard = None, provider = None, first = 0):
    classes = _recorder_targets(model, layers) if _forward_swapping_capture() else set()
    # transformers 4.x capture wrappers on module.forward would stay installed when a micro-batch is unwound.
    owners = ([model] if model is not None else []) + list(layers)
    forwards_before = {id(m): (m, m.__dict__.get("forward", _MISSING)) for o in owners for m in o.modules()}
    nn_module = torch.nn.modules.module
    if first and (nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks or any(
            getattr(m, "_unsloth_pipeline_stand_in", False) or m._backward_hooks or m._backward_pre_hooks
            for m, _ in forwards_before.values())):
        first = 0
    try:
        forwards = [m for m, _ in forwards_before.values() if type(m) in classes] if classes else []
        holder = []
        try:
            with _collector_mirror_scope():
                return _execute_window_body(layers, micro_fns, swapper, model, n, watched, roll_back, agreement,
                                            forwards, rng_plan, rng_trace, buffer_guard = buffer_guard,
                                            holder = holder, provider = provider, first = first)
        except BaseException:
            if holder:
                holder[0].mappings.restore()
                holder[0].restore_states()
            raise
    finally:
        for m, before in forwards_before.values():
            now = m.__dict__.get("forward", _MISSING)
            if now is not before:
                if before is _MISSING:
                    m.__dict__.pop("forward", None)
                else:
                    m.__dict__["forward"] = before


_MISSING = object()


def _execute_window_body(layers, micro_fns, swapper, model, n, watched, roll_back, agreement, forwards,
                         rng_plan = None, rng_trace = None, buffer_guard = None, holder = None, provider = None,
                         first = 0):
    device, streams = None, ()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device())
        devices = {device} | {torch.device(d) for d in getattr(swapper, "_peak_devs", ())}
        for owner in ([model] if model is not None else []) + list(layers):
            devices.update(t.device for t in (*owner.parameters(), *owner.buffers()) if t.is_cuda)
        streams = tuple(torch.cuda.current_stream(d) for d in sorted(devices, key = lambda d: d.index or 0))
    w = _Window(layers, n, swapper, device, streams, provider = provider)
    if holder is not None:
        holder.append(w)
    outer_roll_back = roll_back

    def roll_back(reason):
        w.mappings.restore()
        w.restore_states()
        return outer_roll_back(reason)

    w.agreement = agreement
    w.rng_devices = _rng_devices()
    start = rng_snapshot(w.rng_devices)
    w.rng_start = [start]
    for m in range(n - 1):
        planned = rng_plan[m] if rng_plan is not None and m < len(rng_plan) else None
        w.rng_start.append(rng_advance(w.rng_start[-1], planned if planned is not None else ZERO_CONSUMPTION))
    w.rng_cursor, w.rng_end = list(w.rng_start), [None] * n
    w.swap_modules, w.swap_ids = forwards, {id(m) for m in forwards}
    w.call_state = _CALL_STATE[0] = _CallState(layers)
    w.swap_originals = [m.__dict__.get("forward", _MISSING) for m in forwards]
    w.signatures = [w._call_signature(l) for l in range(w.L)]
    buffers = buffer_guard if buffer_guard is not None else _BufferGuard(layers)
    if buffer_guard is None:
        buffers.snapshot()
    w.caller_grad, w.caller_autocast = torch.is_grad_enabled(), _autocast_state()
    epoch = compile_epoch()
    _provider_call(provider, "begin")
    try:
        if first:
            # Only the checkpointed embedding output leaf may lose its grad, never inputs_embeds; weakly referenced.
            leaves = []

            def record(module, args, out):
                if (isinstance(out, torch.Tensor) and out.requires_grad and out.is_leaf
                        and not isinstance(out, torch.nn.Parameter)):
                    leaves.append(weakref.ref(out))

            try:
                embedding = model.get_input_embeddings()
            except (AttributeError, NotImplementedError):
                embedding = None
            if type(embedding) is torch.nn.Embedding and not embedding.weight.requires_grad:
                w.input_hooks.append(embedding.register_forward_hook(record))
        with _intercept(w, layers) as orig_calls:
            events = []
            try:
                _WORKERS.run(w, micro_fns, events)
                for done in events:
                    while not done.wait(0.5):
                        pass
            except BaseException:
                with w.cv:
                    if w.abort_reason is None:
                        w.abort_reason = "interrupted"
                    w.cv.notify_all()
                for done in events:
                    done.wait()
                raise
            if rng_trace is not None:
                rng_trace[:] = list(zip(w.rng_start, w.rng_end))
            if w.abort_reason is None:
                for m in range(n):
                    if w.rng_end[m] is None:
                        w.abort_reason = f"micro-batch {m} finished without its generator state"
                        break
                    if m + 1 < n and not rng_same(w.rng_end[m], w.rng_start[m + 1]):
                        _STATS["rng_mismatches"] += 1
                        w.abort_reason = (f"random draws of micro-batch {m} differ from the plan (micro-batch "
                                          f"{m + 1} started from another generator state than standard accumulation)")
                        break
            if w.abort_reason is None and any(out is not None and out.grad is not None
                                              for row in w.outs[:-1] for out in row):
                # Autograd would interleave those contributions with the decoder's; the window adds them first.
                w.abort_reason = "a loss directly uses an intermediate decoder output"
            if w.abort_reason is None and any(t.grad is not None for row in w.consumed for t in row.values()):
                w.abort_reason = "a loss directly uses a tensor one decoder layer passes to another"
            if w.abort_reason is None and any(out is None or out.grad is None for out in w.outs[-1]):
                # A targeted backward (inputs = ...) or a loss that never reaches the last decoder output.
                w.abort_reason = "a micro-batch did not backpropagate into the last decoder output"
            if w.abort_reason is None and any(w.input_used):
                w.abort_reason = ("a loss part backpropagated into the first decoder layer's input directly "
                                  "(a loss on the embedding output)")
            if w.abort_reason is None and buffers.changed():
                w.abort_reason = ("a decoder layer wrote one of its buffers in the forward (an expert bias or token "
                                  "counter update), which standard accumulation does between micro-batches")
            if w.abort_reason is None and any(
                    s is not None and (s[0][0] if s[2] == 0 else s[1][s[2]]).grad is not None
                    for row in w.saved for s in row):
                w.abort_reason = "a loss used a decoder layer's recorded input (output_hidden_states)"
            if w.abort_reason is None and any(p.grad is not g or (g is not None and g._version != v)
                                              for p, g, v in watched):
                w.abort_reason = "a loss part wrote a decoder layer weight's gradient (a regulariser on it)"
            if w.abort_reason is None and w.mappings.used_published():
                w.abort_reason = ("a loss or another decoder layer used a tensor a decoder layer wrote into a mapping "
                                  "passed to every layer")
            if w.abort_reason is None and compile_epoch() != epoch:
                w.abort_reason = f"{COMPILED_IN_WINDOW} (forward: {_epoch_change(epoch, compile_epoch())})"
            if w.abort_reason is None and agreement.due("backward"):
                # The decoder backward issues the layout's collectives: every rank enters it or none does.
                if not agreement.vote(True):
                    w.abort_reason = _DISAGREE
    finally:
        # A reused input tensor's hooks must not keep the window alive.
        for handle in w.input_hooks:
            handle.remove()
        w.input_hooks.clear()
        if w.swapper is not None:
            for l in sorted(w.held):
                w.swapper.unhold(l)
            w.held.clear()
    if w.abort_reason is not None:
        w.saved = w.outs = w.h0 = w.aux = w.routing = w.graphs = w.states = w.carried = w.consumed = None
        error, w.error = w.error, None
        if error is not None and (agreement.stage == 1 or
                                  (not is_out_of_memory(error) and not _recompile_limit(error))):
            # Loss parts may have run collectives a rollback vote could pair with: raise as a standard step would.
            raise error
        if error is not None and _NO_COMPILE_MESSAGE in str(error):
            w.abort_reason = f"{COMPILED_IN_WINDOW} (forward: {_first_line(error)})"
        if error is not None:
            # Traceback frames hold the failed forward's tensors: free them before the caller's standard step.
            traceback.clear_frames(error.__traceback__)
            error.__traceback__ = None
        del error
        return roll_back(w.abort_reason)
    # Standard accumulation leaves the generators where the last micro-batch ended.
    rng_load(w.rng_end[-1])
    _mirror_settle()   # the decoder backward sees the collector state standard training's backward sees
    try:
        with _no_compiles():
            if first:
                allowed = {id(t) for t in (ref() for ref in leaves) if t is not None and not t._backward_hooks}
                cut = swapper.cut_for(first)
                if (not cut or any(b.pending for b in swapper.blocks[:cut]) or len(allowed) != n
                        or any(h is None or h._backward_hooks or (not h.is_leaf and h.retains_grad) for h in w.h0)
                        or _grad_observable(w.h0, allowed)):
                    first = 0
                else:
                    swapper._backward_cut = cut
            w.backward(orig_calls, first = first)
    except Exception as error:
        # With strict_backward, raise unless after_collectives is set: other ranks are still inside the backward.
        if (not is_out_of_memory(error) and not isinstance(error, _ReplayAbort) and not _recompile_limit(error)) or \
                (getattr(provider, "strict_backward", False) and not getattr(error, "after_collectives", False)):
            raise
        reason = ("out of memory in the decoder backward" if is_out_of_memory(error)
                  else str(error) if isinstance(error, _ReplayAbort)
                  else f"{COMPILED_IN_WINDOW} (decoder backward: {_first_line(error)})"
                  if _NO_COMPILE_MESSAGE in str(error)
                  else "torch.compile recompile limit in the decoder backward")
        traceback.clear_frames(error.__traceback__)
        del error
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back(reason)
    if compile_epoch() != epoch:
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back(f"{COMPILED_IN_WINDOW} (decoder backward: {_epoch_change(epoch, compile_epoch())})")
    if buffers.changed():
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back("a decoder layer wrote one of its buffers in the decoder backward (recompute)")
    if w.mappings.used_published():
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back("a decoder layer's backward used a tensor another decoder layer wrote into a shared mapping")
    if not agreement.vote(True):
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back(_DISAGREE)
    if not w.call_state.strays and w.call_state.versions is not None and w.call_state.first is not None:
        _OWN_WRITES.add(w.call_state.first)
    if w.call_state.keys:
        w.call_state.load(n - 1)   # standard accumulation ends with the last micro-batch's per-call caches
    return w.results, None
